//! A bounded FIFO for each transaction, with competing subscribers.
//!
//! A push wakes all subscribers waiting on that transaction. Only one can
//! take each event. Pending receives reserve nothing, so cancelling a wait
//! leaves the event for another subscriber or the transaction decision.
//!
//! ```
//! use txn_lock::{queue::event::EventQueue, Error};
//!
//! # futures::executor::block_on(async {
//! let queue = EventQueue::new(2);
//! let mut events = queue.subscribe(1).unwrap();
//! queue.push(1, "first").unwrap();
//! queue.push(1, "second").unwrap();
//! assert_eq!(events.recv().await, Ok("first"));
//! assert_eq!(queue.commit(1), Ok(vec!["second"]));
//! assert_eq!(events.recv().await, Err(Error::Committed));
//! # });
//! ```

use std::collections::{BTreeMap, VecDeque};
use std::mem;
use std::sync::{Arc, Mutex, MutexGuard, Weak};

use tokio::sync::Notify;

use crate::Error;

struct Pending<E> {
    events: VecDeque<E>,
    changed: Arc<Notify>,
    subscribers: usize,
}

impl<E> Drop for Pending<E> {
    fn drop(&mut self) {
        // Decisions, finalization and the last queue owner all retire the
        // pending state outside the mutex. A waker may immediately re-enter.
        self.changed.notify_waiters();
    }
}

enum Transaction<E> {
    Open(Pending<E>),
    Closed(Error),
}

impl<E> Transaction<E> {
    fn open() -> Self {
        Self::Open(Pending {
            events: VecDeque::new(),
            changed: Arc::new(Notify::new()),
            subscribers: 0,
        })
    }

    fn pending(&mut self) -> Result<&mut Pending<E>, Error> {
        match self {
            Self::Open(pending) => Ok(pending),
            Self::Closed(reason) => Err(reason.clone()),
        }
    }
}

struct State<I, E> {
    entries: BTreeMap<I, Transaction<E>>,
    finalized: Option<I>,
}

impl<I: Ord, E> State<I, E> {
    fn check(&self, id: &I) -> Result<(), Error> {
        if self.finalized.as_ref().is_some_and(|cutoff| id <= cutoff) {
            Err(Error::Outdated)
        } else {
            Ok(())
        }
    }
}

enum Admission<E> {
    Push(E),
    Subscribe,
}

// Only producer handles own this value. A subscriber temporarily upgrading
// its weak state reference must not extend the lifetime of the queue.
struct Owner<I, E> {
    capacity: usize,
    state: Arc<Mutex<State<I, E>>>,
}

impl<I, E> Drop for Owner<I, E> {
    fn drop(&mut self) {
        // Even poisoned bookkeeping must be discarded on shutdown.
        let mut state = self.state.lock().unwrap_or_else(|err| err.into_inner());
        let entries = mem::take(&mut state.entries);
        drop(state);
        drop(entries);
    }
}

/// A synchronous producer and lifecycle handle. Clones share the same queues.
/// Callers bound the number of live transaction IDs and waiting subscribers.
pub struct EventQueue<I, E> {
    owner: Arc<Owner<I, E>>,
}

impl<I, E> Clone for EventQueue<I, E> {
    fn clone(&self) -> Self {
        Self {
            owner: self.owner.clone(),
        }
    }
}

impl<I: Ord, E> EventQueue<I, E> {
    /// Construct a queue with a positive limit on unread events per transaction.
    /// Panics if `capacity` is zero.
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "event queue capacity must be positive");
        Self {
            owner: Arc::new(Owner {
                capacity,
                state: Arc::new(Mutex::new(State {
                    entries: BTreeMap::new(),
                    finalized: None,
                })),
            }),
        }
    }

    fn state(&self) -> MutexGuard<'_, State<I, E>> {
        self.owner
            .state
            .lock()
            .expect("transaction bookkeeping poisoned")
    }

    fn admit(&self, id: I, request: Admission<E>) -> Result<Arc<Notify>, Error> {
        let mut state = self.state();
        state.check(&id)?;
        // Only transfer the key on first use. Otherwise its destructor must
        // run after the mutex guard is released.
        let entry = match state.entries.get_mut(&id) {
            Some(entry) => entry,
            None => state.entries.entry(id).or_insert_with(Transaction::open),
        };
        let pending = entry.pending()?;
        match request {
            Admission::Push(_) if pending.events.len() == self.owner.capacity => {
                return Err(Error::Saturated);
            }
            Admission::Push(event) => pending.events.push_back(event),
            Admission::Subscribe => pending.subscribers += 1,
        }
        Ok(pending.changed.clone())
    }

    /// Enqueue immediately, returning [`Error::Saturated`] if the queue is full.
    pub fn push(&self, txn_id: I, event: E) -> Result<(), Error> {
        self.admit(txn_id, Admission::Push(event))?.notify_waiters();
        Ok(())
    }

    /// Subscribe to the remaining backlog and future events at `txn_id`.
    pub fn subscribe(&self, txn_id: I) -> Result<Subscription<I, E>, Error>
    where
        I: Clone,
    {
        let changed = self.admit(txn_id.clone(), Admission::Subscribe)?;
        Ok(Subscription {
            txn_id,
            changed,
            state: Arc::downgrade(&self.owner.state),
        })
    }

    /// Seal a transaction and return its unread events in order. A repeated
    /// commit returns an empty vector. A previous rollback is an error.
    pub fn commit(&self, txn_id: I) -> Result<Vec<E>, Error> {
        self.decide(txn_id, Error::Committed)
    }

    /// Roll back and return unread events in order. A repeated rollback
    /// returns an empty vector. A previous commit is an error.
    pub fn rollback(&self, txn_id: &I) -> Result<Vec<E>, Error>
    where
        I: Clone,
    {
        self.decide(txn_id.clone(), Error::RolledBack)
    }

    fn decide(&self, id: I, reason: Error) -> Result<Vec<E>, Error> {
        let previous = {
            let mut state = self.state();
            state.check(&id)?;
            match state.entries.get_mut(&id) {
                Some(Transaction::Closed(old)) => {
                    return if *old == reason {
                        Ok(Vec::new())
                    } else {
                        Err(old.clone())
                    };
                }
                Some(entry) => Some(mem::replace(entry, Transaction::Closed(reason))),
                None => state.entries.insert(id, Transaction::Closed(reason)),
            }
        };
        match previous {
            Some(Transaction::Open(mut pending)) => Ok(mem::take(&mut pending.events).into()),
            _ => Ok(Vec::new()),
        }
    }

    /// Discard events and decisions through `cutoff` (inclusive) and wake
    /// affected subscribers with [`Error::Outdated`]. Older cutoffs are no-ops.
    pub fn finalize(&self, cutoff: I) -> Result<(), Error> {
        let mut state = self.state();
        if state.check(&cutoff).is_err() {
            return Ok(());
        }

        let mut keep = state.entries.split_off(&cutoff);
        let at_cutoff = keep.remove_entry(&cutoff);
        let older = mem::replace(&mut state.entries, keep);
        let prior = state.finalized.replace(cutoff);
        drop(state);
        drop((older, at_cutoff, prior));
        Ok(())
    }
}

/// A consumer bound to one transaction. It does not keep the queue alive.
/// After the last [`EventQueue`] is dropped, receives return [`Error::Outdated`].
pub struct Subscription<I: Ord, E> {
    txn_id: I,
    changed: Arc<Notify>,
    state: Weak<Mutex<State<I, E>>>,
}

impl<I: Ord, E> Subscription<I, E> {
    /// Take the oldest unread event, or return [`Error::WouldBlock`] if empty.
    pub fn try_recv(&self) -> Result<E, Error> {
        let shared = self.state.upgrade().ok_or(Error::Outdated)?;
        let mut state = shared.lock().expect("transaction bookkeeping poisoned");
        let entry = state.entries.get_mut(&self.txn_id).ok_or(Error::Outdated)?;
        entry.pending()?.events.pop_front().ok_or(Error::WouldBlock)
    }

    /// Wait for one event. A decision ends the wait with [`Error::Committed`]
    /// or [`Error::RolledBack`]. Finalization supersedes either decision.
    pub async fn recv(&mut self) -> Result<E, Error> {
        loop {
            // notify_waiters covers notifications since the future was created,
            // even if the push happened before its first poll.
            let changed = self.changed.notified();
            match self.try_recv() {
                Err(Error::WouldBlock) => {
                    #[cfg(test)]
                    tests::before_wait();

                    changed.await;
                }
                result => return result,
            }
        }
    }
}

impl<I: Ord, E> Drop for Subscription<I, E> {
    fn drop(&mut self) {
        let Some(shared) = self.state.upgrade() else {
            return;
        };
        let Ok(mut state) = shared.lock() else { return };
        if let Some(Transaction::Open(pending)) = state.entries.get_mut(&self.txn_id) {
            pending.subscribers -= 1;
            if pending.subscribers == 0 && pending.events.is_empty() {
                let empty = state.entries.remove_entry(&self.txn_id);
                drop(state);
                drop(empty);
            }
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/event.rs"]
mod tests;
