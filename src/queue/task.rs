//! A bounded queue of caller-driven transactional tasks.
//!
//! The caller owns and polls each task. Permits never spawn work or hold a mutex
//! across execution. Dropping an unfinished task fails its transaction.
//!
//! ```
//! use txn_lock::queue::task::TaskQueue;
//!
//! # async fn example() {
//! let queue = TaskQueue::<u64, &str>::new(16);
//! let mut task = queue.start(1).await.unwrap();
//! task.record("mutation").unwrap();
//! // Execute the operation represented by the record here.
//! task.complete().unwrap();
//! let mut operation = queue.operation().await.unwrap();
//! assert_eq!(operation.commit(&1).unwrap(), Some(vec!["mutation"]));
//! operation.complete();
//! # }
//! ```

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

use get_size::GetSize;
use tokio::sync::{Semaphore, SemaphorePermit};

use crate::Error;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Status {
    Active,
    Running,
    Failed,
    Committed,
    RolledBack,
}

struct Entry<O> {
    status: Status,
    outputs: Vec<O>,
    // Cache intrinsic heap accounting while outputs remain immutable. Repeated
    // bounded appends must not rescan all earlier payloads.
    heap_size: Option<usize>,
}

struct State<I, O> {
    finalized: Option<I>,
    entries: BTreeMap<I, Entry<O>>,
}

impl<I: Ord, O> State<I, O> {
    fn check(&self, id: &I) -> Result<(), Error> {
        if self.finalized.as_ref().is_some_and(|cutoff| id <= cutoff) {
            Err(Error::Outdated)
        } else {
            Ok(())
        }
    }

    fn check_start(
        &self,
        id: &I,
        capacity: usize,
        accepts: &impl Fn(&[O]) -> bool,
    ) -> Result<(), Error> {
        self.check(id)?;
        let outputs = if let Some(entry) = self.entries.get(id) {
            match entry.status {
                Status::Active => {}
                Status::Running => return Err(Error::Busy),
                Status::Failed => return Err(Error::Failed),
                Status::Committed => return Err(Error::Committed),
                Status::RolledBack => return Err(Error::RolledBack),
            }

            entry.outputs.as_slice()
        } else {
            &[]
        };

        if !accepts(outputs) {
            return Err(Error::Conflict);
        }

        if outputs.len() == capacity {
            return Err(Error::Saturated);
        }

        Ok(())
    }

    fn admit(&mut self, id: I) -> Result<&mut Entry<O>, Error> {
        self.check(&id)?;
        Ok(self.entries.entry(id).or_insert_with(|| Entry {
            status: Status::Active,
            outputs: vec![],
            heap_size: Some(0),
        }))
    }

    fn entry(&mut self, id: &I) -> Result<&mut Entry<O>, Error> {
        self.check(id)?;
        self.entries.get_mut(id).ok_or(Error::Conflict)
    }
}

struct Shared<I, O> {
    state: Mutex<State<I, O>>,
    preparation: Semaphore,
}

/// Pending outputs and live decisions for one transactional owner.
/// Capacity bounds outputs per transaction; the caller separately bounds live transactions.
/// Clones share one owner. An interrupted operation makes every clone unusable.
pub struct TaskQueue<I, O> {
    capacity: usize,
    shared: Arc<Shared<I, O>>,
}

impl<I, O> Clone for TaskQueue<I, O> {
    fn clone(&self) -> Self {
        Self {
            capacity: self.capacity,
            shared: self.shared.clone(),
        }
    }
}

impl<I: Ord, O> TaskQueue<I, O> {
    /// Create an unpublished queue with a positive per-transaction capacity.
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "task queue capacity must be positive");
        Self {
            capacity,
            shared: Arc::new(Shared {
                state: Mutex::new(State {
                    finalized: None,
                    entries: BTreeMap::new(),
                }),
                preparation: Semaphore::new(1),
            }),
        }
    }

    fn state(&self) -> Result<MutexGuard<'_, State<I, O>>, Error> {
        let state = self
            .shared
            .state
            .lock()
            .expect("transaction bookkeeping poisoned");

        if self.shared.preparation.is_closed() {
            Err(Error::Interrupted)
        } else {
            Ok(state)
        }
    }

    /// Require an unused queue before delegating it to a new owner.
    pub fn validate_fresh(&self) -> Result<(), Error> {
        let _permit = self
            .shared
            .preparation
            .try_acquire()
            .map_err(|_| Error::Conflict)?;

        let state = self.state()?;
        if state.finalized.is_none() && state.entries.is_empty() {
            Ok(())
        } else {
            Err(Error::Conflict)
        }
    }

    /// Register an identity without retaining the caller's transaction capability.
    pub fn register(&self, id: I) -> Result<(), Error> {
        self.state()?.admit(id).map(|_| ())
    }

    /// Check an observation without registration, rejecting failed or rolled-back transactions.
    pub fn readable(&self, id: I) -> Result<(), Error> {
        let state = self.state()?;
        state.check(&id)?;
        match state.entries.get(&id).map(|entry| entry.status) {
            Some(Status::Failed) => Err(Error::Failed),
            Some(Status::RolledBack) => Err(Error::RolledBack),
            _ => Ok(()),
        }
    }

    /// Reserve one output before preparation, releasing lifecycle exclusion before
    /// returning. Preparation and execution overlap other transactions' decisions.
    /// Requests within one transaction remain ordered so execution and replay
    /// cannot disagree. Waiting for admission registers no work. The caller bounds live
    /// admissions and enforces its deadline by cancelling this future.
    pub async fn start(&self, id: I) -> Result<Task<'_, I, O>, Error>
    where
        I: Clone,
    {
        self.start_if(id, |_| true).await
    }

    /// Admit a task only if its prior outputs pass a synchronous predicate.
    /// The predicate is checked before waiting and again under the admission lock.
    /// It runs under the bookkeeping lock and must not call the queue.
    /// A rejection leaves prior work eligible for a decision.
    pub async fn start_if(
        &self,
        id: I,
        accepts: impl Fn(&[O]) -> bool,
    ) -> Result<Task<'_, I, O>, Error>
    where
        I: Clone,
    {
        self.state()?.check_start(&id, self.capacity, &accepts)?;
        let preparation = self.operation().await?;
        let (outputs, heap_size) = {
            let mut state = self.state()?;
            // A decision or another task may have completed while admission waited.
            state.check_start(&id, self.capacity, &accepts)?;
            let entry = state.admit(id.clone())?;
            entry.status = Status::Running;
            (std::mem::take(&mut entry.outputs), entry.heap_size.take())
        };

        preparation.complete();

        Ok(Task {
            queue: self,
            position: outputs.len(),
            outputs,
            heap_size,
            id: Some(id),
        })
    }

    /// Await exclusive admission/lifecycle ownership, without excluding admitted tasks.
    /// Cancelling before acquisition selects no decision and does not interrupt the owner.
    pub async fn operation(&self) -> Result<Operation<'_, I, O>, Error> {
        let permit = self
            .shared
            .preparation
            .acquire()
            .await
            .map_err(|_| Error::Interrupted)?;

        Ok(Operation {
            queue: self,
            _permit: permit,
            armed: false,
        })
    }
}

/// One caller-owned task keeps its transaction Running until completion or drop.
/// This status describes admitted queue work, not collection locking.
/// Dropping without completion fails the transaction and preserves its output.
pub struct Task<'a, I: Ord, O> {
    queue: &'a TaskQueue<I, O>,
    position: usize,
    outputs: Vec<O>,
    heap_size: Option<usize>,
    id: Option<I>,
}

impl<I: Ord, O> Task<'_, I, O> {
    /// Record exactly once, before executing the selected operation.
    pub fn record(&mut self, output: O) -> Result<(), Error> {
        self.check_record()?;
        self.outputs.push(output);
        self.heap_size = None;

        Ok(())
    }

    fn check_record(&self) -> Result<(), Error> {
        self.queue
            .state()?
            .check(self.id.as_ref().expect("active task"))?;
        if self.outputs.len() != self.position {
            return Err(Error::Conflict);
        }

        Ok(())
    }

    /// Record after admitting the actual heap footprint of the complete output
    /// vector. The caller supplies its owning resource's finite retained-byte
    /// bound; inline container/envelope bytes belong to that owner. Accounting and
    /// allocation run on task-owned outputs, outside shared bookkeeping locks.
    /// Previously measured outputs must retain their reported heap footprint;
    /// callers must not mutate retained payloads through shared aliases.
    pub fn record_bounded(&mut self, output: O, max_heap_size: usize) -> Result<(), Error>
    where
        O: GetSize,
    {
        self.check_record()?;
        let previous = match self.heap_size {
            Some(size) => size,
            None => self.outputs.iter().try_fold(0_usize, |size, output| {
                size.checked_add(output.get_heap_size())
                    .ok_or(Error::Saturated)
            })?,
        };
        let heap = previous
            .checked_add(output.get_heap_size())
            .ok_or(Error::Saturated)?;
        let available = max_heap_size.checked_sub(heap).ok_or(Error::Saturated)?;
        let max_capacity = available
            .checked_div(std::mem::size_of::<O>())
            .unwrap_or(usize::MAX);
        let required = self.outputs.len().checked_add(1).ok_or(Error::Saturated)?;
        if required > max_capacity {
            return Err(Error::Saturated);
        }

        if required > self.outputs.capacity() {
            let target = self
                .outputs
                .capacity()
                .saturating_mul(2)
                .max(4)
                .min(max_capacity)
                .min(self.queue.capacity);
            self.outputs
                .try_reserve_exact(target - self.outputs.len())
                .map_err(|_| Error::Saturated)?;
        }

        if self.outputs.capacity() > max_capacity {
            return Err(Error::Saturated);
        }

        self.outputs.push(output);
        self.heap_size = Some(heap);
        Ok(())
    }

    /// A successful task must have recorded its output.
    pub fn complete(mut self) -> Result<(), Error> {
        {
            let mut state = self.queue.state()?;
            let entry = state.entry(self.id.as_ref().expect("active task"))?;
            if self.outputs.len() != self.position + 1 {
                return Err(Error::Failed);
            }

            entry.outputs = std::mem::take(&mut self.outputs);
            entry.heap_size = self.heap_size;
            entry.status = Status::Active;
        }

        self.id.take();
        Ok(())
    }
}

impl<I: Ord, O> Drop for Task<'_, I, O> {
    fn drop(&mut self) {
        if let Some(id) = &self.id {
            // Lifecycle cannot remove an entry while this task owns execution.
            if let Ok(mut state) = self.queue.shared.state.lock() {
                let entry = state.entries.get_mut(id).expect("active task");
                entry.outputs = std::mem::take(&mut self.outputs);
                entry.heap_size = self.heap_size;
                entry.status = Status::Failed;
            } else {
                // Poison already prevents reuse. Drop must not panic while unwinding.
                self.queue.shared.preparation.close();
            }
        }
    }
}

/// Exclusive lifecycle access. Arming requires explicit successful completion.
/// Cancellation cannot return an error, so interruption is latched for all clones.
/// The caller owns recovery or shutdown policy; the queue cannot repair external effects.
pub struct Operation<'a, I: Ord, O> {
    queue: &'a TaskQueue<I, O>,
    _permit: SemaphorePermit<'a>,
    armed: bool,
}

impl<I: Ord, O> Operation<'_, I, O> {
    /// Arm before starting an external effect whose interruption requires reopening.
    pub fn arm(&mut self) {
        self.armed = true;
    }

    /// Seal successful outputs, retaining the decision until finalization.
    /// Unseen identities are admitted as read-only transactions.
    /// None is a duplicate commit; Some(empty) is a newly committed read-only transaction.
    /// Sealing arms the permit before removing outputs from the queue.
    pub fn commit(&mut self, id: &I) -> Result<Option<Vec<O>>, Error>
    where
        I: Clone,
    {
        let mut state = self.queue.state()?;
        let entry = state.admit(id.clone())?;
        match entry.status {
            Status::Committed => return Ok(None),
            Status::Running => return Err(Error::Busy),
            Status::Failed => return Err(Error::Failed),
            Status::RolledBack => return Err(Error::RolledBack),
            Status::Active => {}
        }

        self.armed = true;
        entry.status = Status::Committed;
        entry.heap_size = Some(0);
        Ok(Some(std::mem::take(&mut entry.outputs)))
    }

    /// Validate rollback before the caller delegates its external effect.
    /// An unseen identity above the cutoff is eligible for rollback.
    pub fn check_rollback(&self, id: &I) -> Result<bool, Error> {
        let state = self.queue.state()?;
        state.check(id)?;
        match state.entries.get(id).map(|entry| entry.status) {
            Some(Status::Running) => Err(Error::Busy),
            Some(Status::Committed) => Err(Error::Committed),
            Some(Status::RolledBack) => Ok(false),
            _ => Ok(true),
        }
    }

    /// Discard outputs only after the caller's rollback succeeds.
    pub fn rollback(&mut self, id: &I) -> Result<(), Error>
    where
        I: Clone,
    {
        self.check_rollback(id)?;
        let mut state = self.queue.state()?;
        let entry = state.admit(id.clone())?;
        entry.status = Status::RolledBack;
        entry.outputs = Vec::new();
        entry.heap_size = Some(0);
        Ok(())
    }

    /// Check covered tasks before the caller finalizes external state.
    pub fn check_finalize(&self, cutoff: &I) -> Result<(), Error> {
        self.queue
            .state()?
            .entries
            .range(..=cutoff)
            .try_for_each(|(_, entry)| match entry.status {
                Status::Running => Err(Error::Busy),
                _ => Ok(()),
            })
    }

    /// Advance the cutoff after the caller's finalization succeeds; older cutoffs are no-ops.
    pub fn finalize(&mut self, cutoff: I) -> Result<(), Error> {
        self.check_finalize(&cutoff)?;
        let mut state = self.queue.state()?;
        if state
            .finalized
            .as_ref()
            .is_some_and(|prior| prior >= &cutoff)
        {
            return Ok(());
        }

        state.entries.retain(|id, _| id > &cutoff);
        state.finalized = Some(cutoff);
        Ok(())
    }

    #[cfg(test)]
    fn pending(&self) -> Vec<O>
    where
        O: Clone,
    {
        self.queue
            .state()
            .unwrap()
            .entries
            .values()
            .flat_map(|entry| entry.outputs.iter().cloned())
            .collect()
    }

    /// Acknowledge completion of all external effects before releasing exclusion.
    pub fn complete(mut self) {
        self.armed = false;
    }
}

impl<I: Ord, O> Drop for Operation<'_, I, O> {
    fn drop(&mut self) {
        if self.armed {
            // Serialize closure with health checks before releasing the permit.
            let _state = self.queue.shared.state.lock();
            self.queue.shared.preparation.close();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::TaskQueue;
    use crate::Error;

    #[tokio::test]
    async fn admission_order_capacity_and_decisions() {
        let queue = TaskQueue::new(2);
        for output in [10, 20] {
            let mut task = queue.start(1).await.unwrap();
            let operation = queue.operation().await.unwrap();
            assert_eq!(operation.check_rollback(&1), Err(Error::Busy));
            operation.complete();
            assert_eq!(queue.start(1).await.err(), Some(Error::Busy));
            assert_eq!(queue.readable(1), Ok(()));
            queue.register(2).unwrap();
            task.record(output).unwrap();
            assert_eq!(queue.readable(1), Ok(()));
            assert_eq!(task.record(99), Err(Error::Conflict));
            task.complete().unwrap();
        }

        assert_eq!(queue.start(1).await.err(), Some(Error::Saturated));
        assert_eq!(
            queue.start_if(1, <[_]>::is_empty).await.err(),
            Some(Error::Conflict)
        );

        let mut operation = queue.operation().await.unwrap();
        assert_eq!(operation.commit(&1).unwrap(), Some(vec![10, 20]));
        assert!(operation.pending().is_empty());
        operation.complete();

        let mut operation = queue.operation().await.unwrap();
        assert_eq!(operation.commit(&1).unwrap(), None);
        assert_eq!(operation.check_rollback(&1), Err(Error::Committed));
        assert_eq!(operation.rollback(&1), Err(Error::Committed));
        operation.complete();
        assert_eq!(queue.start(1).await.err(), Some(Error::Committed));
        let mut task = queue.start(2).await.unwrap();
        task.record(30).unwrap();
        task.complete().unwrap();
    }

    #[tokio::test]
    async fn preparing_later_work_allows_earlier_decisions() {
        let queue = TaskQueue::new(2);
        let mut earlier = queue.start(1).await.unwrap();
        earlier.record(10).unwrap();
        earlier.complete().unwrap();
        let later = queue.start(2).await.unwrap();
        let mut operation = queue.operation().await.unwrap();
        assert_eq!(operation.commit(&1).unwrap(), Some(vec![10]));
        assert_eq!(operation.commit(&2), Err(Error::Busy));
        assert_eq!(operation.check_finalize(&2), Err(Error::Busy));
        operation.finalize(1).unwrap();
        operation.complete();
        drop(later);
        assert_eq!(queue.readable(2), Err(Error::Failed));
    }

    #[tokio::test]
    async fn failed_tasks_retain_outputs_until_rollback_or_cutoff() {
        let queue = TaskQueue::new(1);
        assert_eq!(queue.start(1).await.unwrap().complete(), Err(Error::Failed));
        assert_eq!(queue.readable(1), Err(Error::Failed));
        {
            let mut operation = queue.operation().await.unwrap();
            assert_eq!(operation.commit(&1), Err(Error::Failed));
            assert!(operation.pending().is_empty());
            assert!(operation.check_rollback(&1).unwrap());
            operation.rollback(&1).unwrap();
            assert!(!operation.check_rollback(&1).unwrap());
            operation.rollback(&1).unwrap();
            assert_eq!(operation.commit(&1), Err(Error::RolledBack));
        }

        assert_eq!(queue.readable(1), Err(Error::RolledBack));
        let mut task = queue.start(2).await.unwrap();
        task.record(42).unwrap();
        drop(task);
        let mut operation = queue.operation().await.unwrap();
        assert_eq!(operation.pending(), vec![42]);
        assert_eq!(operation.commit(&2), Err(Error::Failed));
        operation.finalize(2).unwrap();
        operation.finalize(1).unwrap();
        operation.finalize(2).unwrap();
        assert!(operation.pending().is_empty());
        assert_eq!(operation.commit(&2), Err(Error::Outdated));
        assert_eq!(operation.rollback(&2), Err(Error::Outdated));
        operation.complete();
        assert_eq!(queue.register(1), Err(Error::Outdated));
        assert!(queue.start(3).await.is_ok());
    }

    #[tokio::test]
    async fn finalization_preserves_future_outputs_and_read_only_receipts() {
        let queue = TaskQueue::<u64, u64>::new(1);
        queue.register(1).unwrap();
        let mut operation = queue.operation().await.unwrap();
        assert_eq!(operation.commit(&1).unwrap(), Some(vec![]));
        operation.complete();
        let mut task = queue.start(3).await.unwrap();
        task.record(30).unwrap();
        task.complete().unwrap();
        let mut operation = queue.operation().await.unwrap();
        operation.finalize(2).unwrap();
        assert_eq!(operation.pending(), vec![30]);
        assert_eq!(operation.commit(&1), Err(Error::Outdated));
        assert_eq!(operation.commit(&3).unwrap(), Some(vec![30]));
        operation.complete();
    }

    #[tokio::test]
    async fn execution_overlaps_without_blocking_other_transaction_decisions() {
        let queue = TaskQueue::new(2);
        let mut first = queue.start(1).await.unwrap();
        first.record(10).unwrap();
        assert_eq!(queue.start(1).await.err(), Some(Error::Busy));
        let mut later = queue.start(2).await.unwrap();
        later.record(30).unwrap();
        {
            let mut operation = queue.operation().await.unwrap();
            assert_eq!(operation.commit(&1), Err(Error::Busy));
            assert_eq!(operation.check_rollback(&1), Err(Error::Busy));
            assert_eq!(operation.check_finalize(&1), Err(Error::Busy));
            assert_eq!(operation.finalize(1), Err(Error::Busy));
            assert!(
                operation.pending().is_empty(),
                "running tasks own their outputs"
            );
        }

        first.complete().unwrap();
        let mut second = queue.start(1).await.unwrap();
        second.record(20).unwrap();
        second.complete().unwrap();
        assert_eq!(queue.start(1).await.err(), Some(Error::Saturated));
        let mut operation = queue.operation().await.unwrap();
        assert_eq!(operation.commit(&1).unwrap(), Some(vec![10, 20]));
        operation.finalize(1).unwrap();
        operation.complete();
        later.complete().unwrap();
        let mut operation = queue.operation().await.unwrap();
        assert_eq!(operation.commit(&2).unwrap(), Some(vec![30]));
        operation.complete();
    }

    #[tokio::test]
    async fn failure_does_not_exclude_other_transactions() {
        let queue = TaskQueue::new(2);
        let mut first = queue.start(1).await.unwrap();
        first.record(10).unwrap();
        let mut second = queue.start(2).await.unwrap();
        second.record(20).unwrap();
        drop(first);
        second.complete().unwrap();
        let mut operation = queue.operation().await.unwrap();
        assert_eq!(operation.commit(&1), Err(Error::Failed));
        assert_eq!(operation.pending(), vec![10, 20]);
        operation.rollback(&1).unwrap();
        assert_eq!(operation.commit(&2).unwrap(), Some(vec![20]));
        operation.complete();
        let mut independent = queue.start(3).await.unwrap();
        independent.record(30).unwrap();
        independent.complete().unwrap();
    }

    #[tokio::test]
    async fn bounded_records_admit_payload_and_vector_capacity_before_execution() {
        let queue = TaskQueue::<u64, Vec<u8>>::new(8);
        let limit = 4 * std::mem::size_of::<Vec<u8>>() + 64;
        let mut first = queue.start(1).await.unwrap();
        first.record_bounded(Vec::with_capacity(32), limit).unwrap();
        first.complete().unwrap();
        let mut second = queue.start(1).await.unwrap();
        second
            .record_bounded(Vec::with_capacity(32), limit)
            .unwrap();
        second.complete().unwrap();
        let mut rejected = queue.start(1).await.unwrap();
        assert_eq!(
            rejected.record_bounded(Vec::with_capacity(1), limit),
            Err(Error::Saturated)
        );
        drop(rejected);
        let mut operation = queue.operation().await.unwrap();
        assert_eq!(operation.commit(&1), Err(Error::Failed));
        assert_eq!(operation.pending().len(), 2);
        operation.rollback(&1).unwrap();
        operation.complete();
        let mut next = queue.start(2).await.unwrap();
        next.record_bounded(vec![1], limit).unwrap();
        next.complete().unwrap();
        let mut operation = queue.operation().await.unwrap();
        assert_eq!(operation.commit(&2).unwrap().unwrap(), vec![vec![1]]);
        operation.complete();
    }

    #[tokio::test]
    async fn bounded_zero_sized_outputs_still_obey_the_record_limit() {
        let queue = TaskQueue::new(2);
        for _ in 0..2 {
            let mut task = queue.start(1).await.unwrap();
            task.record_bounded((), 0).unwrap();
            task.complete().unwrap();
        }

        assert_eq!(queue.start(1).await.err(), Some(Error::Saturated));
        let mut operation = queue.operation().await.unwrap();
        assert_eq!(operation.commit(&1).unwrap().unwrap().len(), 2);
        operation.complete();
    }

    #[tokio::test]
    async fn bounded_appends_measure_each_immutable_payload_once() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        struct Payload(Arc<AtomicUsize>);
        impl get_size::GetSize for Payload {
            fn get_heap_size(&self) -> usize {
                self.0.fetch_add(1, Ordering::Relaxed);
                64
            }
        }

        let measured = Arc::new(AtomicUsize::new(0));
        let queue = TaskQueue::new(32);
        for _ in 0..32 {
            let mut task = queue.start(1).await.unwrap();
            task.record_bounded(Payload(measured.clone()), 4096)
                .unwrap();
            task.complete().unwrap();
        }

        assert_eq!(measured.load(Ordering::Relaxed), 32);
        let mut operation = queue.operation().await.unwrap();
        assert_eq!(operation.commit(&1).unwrap().unwrap().len(), 32);
        operation.complete();
    }

    #[tokio::test]
    async fn bounded_accounting_can_follow_unmeasured_records() {
        let queue = TaskQueue::new(4);
        let mut first = queue.start(1).await.unwrap();
        first.record(Vec::<u8>::with_capacity(128)).unwrap();
        first.complete().unwrap();
        let mut second = queue.start(1).await.unwrap();
        assert_eq!(second.record_bounded(vec![1], 128), Err(Error::Saturated));
    }

    #[tokio::test]
    async fn interruption_invalidates_all_clones_and_sealed_commits() {
        for sealing in [false, true] {
            let queue = TaskQueue::<u64, u64>::new(1);
            let clone = queue.clone();
            queue.register(1).unwrap();
            let mut live = queue.start(3).await.unwrap();
            live.record(30).unwrap();
            let mut operation = queue.operation().await.unwrap();
            if sealing {
                operation.commit(&1).unwrap();
            } else {
                operation.arm();
            }

            drop(operation);
            if sealing {
                assert_eq!(live.complete(), Err(Error::Interrupted));
            } else {
                drop(live);
            }

            assert_eq!(clone.register(2), Err(Error::Interrupted));
            assert_eq!(clone.readable(1), Err(Error::Interrupted));
            assert_eq!(clone.start(2).await.err(), Some(Error::Interrupted));
            assert_eq!(clone.operation().await.err(), Some(Error::Interrupted));
            assert!(clone.validate_fresh().is_err());
        }
    }

    #[tokio::test]
    async fn rejected_decisions_do_not_interrupt_and_freshness_is_strict() {
        let queue = TaskQueue::<u64, u64>::new(1);
        queue.validate_fresh().unwrap();
        for id in 1..100 {
            queue.readable(id).unwrap();
        }

        queue.validate_fresh().unwrap();
        {
            let mut operation = queue.operation().await.unwrap();
            assert_eq!(operation.commit(&1), Ok(Some(vec![])));
            assert_eq!(operation.commit(&1), Ok(None));
            assert_eq!(operation.check_rollback(&1), Err(Error::Committed));
            assert_eq!(operation.check_rollback(&2), Ok(true));
            operation.rollback(&2).unwrap();
            assert_eq!(operation.check_rollback(&2), Ok(false));
            assert_eq!(operation.commit(&2), Err(Error::RolledBack));
            assert!(queue.validate_fresh().is_err());
            operation.complete();
        }

        assert_eq!(queue.readable(2), Err(Error::RolledBack));
        queue.register(1).unwrap();
        assert!(queue.validate_fresh().is_err());
        let mut operation = queue.operation().await.unwrap();
        operation.finalize(2).unwrap();
        operation.complete();
        assert_eq!(queue.readable(2), Err(Error::Outdated));
        assert_eq!(queue.start(2).await.err(), Some(Error::Outdated));
        {
            let operation = queue.operation().await.unwrap();
            assert_eq!(queue.start(2).await.err(), Some(Error::Outdated));
            operation.complete();
        }

        assert_eq!(queue.readable(3), Ok(()));
        let mut task = queue.start(3).await.unwrap();
        task.record(7).unwrap();
        task.complete().unwrap();
        assert!(queue.validate_fresh().is_err());
    }

    #[tokio::test]
    async fn waiting_owns_no_work_and_revalidates_after_acquisition() {
        let queue = TaskQueue::<u64, u64>::new(1);
        let mut operation = queue.operation().await.unwrap();
        {
            let mut waiting = Box::pin(queue.start(1));
            assert!(futures::poll!(&mut waiting).is_pending());
        }

        assert!(queue.state().unwrap().entries.is_empty());
        let mut waiting = Box::pin(queue.start(2));
        assert!(futures::poll!(&mut waiting).is_pending());
        operation.finalize(2).unwrap();
        operation.complete();
        assert_eq!(waiting.await.err(), Some(Error::Outdated));

        let mut operation = queue.operation().await.unwrap();
        let mut task = Box::pin(queue.start(3));
        let mut decision = Box::pin(queue.operation());
        assert!(futures::poll!(&mut task).is_pending());
        assert!(futures::poll!(&mut decision).is_pending());
        operation.arm();
        drop(operation);
        assert_eq!(task.await.err(), Some(Error::Interrupted));
        assert_eq!(decision.await.err(), Some(Error::Interrupted));
    }

    #[tokio::test]
    async fn conditional_admission_rechecks_prior_outputs_after_waiting() {
        let queue = TaskQueue::new(2);
        let admission = queue.operation().await.unwrap();
        let mut first = Box::pin(queue.start_if(1, <[_]>::is_empty));
        let mut second = Box::pin(queue.start_if(1, <[_]>::is_empty));
        assert!(futures::poll!(&mut first).is_pending());
        assert!(futures::poll!(&mut second).is_pending());
        admission.complete();

        let mut task = first.await.unwrap();
        task.record(7).unwrap();
        task.complete().unwrap();
        assert_eq!(second.await.err(), Some(Error::Conflict));

        let mut operation = queue.operation().await.unwrap();
        assert_eq!(operation.commit(&1).unwrap(), Some(vec![7]));
        operation.complete();
    }

    #[tokio::test]
    async fn cancellation_drops_work_without_spawning_or_selecting_a_decision() {
        for recorded in [false, true] {
            let queue = TaskQueue::new(1);
            let completed = std::sync::atomic::AtomicBool::new(false);
            let mut future = Box::pin(async {
                let mut task = queue.start(1).await.unwrap();
                if recorded {
                    task.record(7).unwrap();
                }

                std::future::pending::<()>().await;
                completed.store(true, std::sync::atomic::Ordering::Relaxed);
                task.complete().unwrap();
            });

            assert!(futures::poll!(&mut future).is_pending());
            drop(future);
            tokio::task::yield_now().await;
            assert!(!completed.load(std::sync::atomic::Ordering::Relaxed));
            let mut operation = queue.operation().await.unwrap();
            assert_eq!(operation.pending().len(), usize::from(recorded));
            assert_eq!(operation.commit(&1), Err(Error::Failed));
            operation.rollback(&1).unwrap();
            assert!(operation.pending().is_empty());
            operation.complete();
            let mut task = queue.start(2).await.unwrap();
            task.record(8).unwrap();
            task.complete().unwrap();
        }
    }
}
