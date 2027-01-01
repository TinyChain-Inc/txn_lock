//! Public contracts for a caller-driven event queue.

use std::future::Future;
use std::pin::pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::task::{Context, Poll, Wake, Waker};

use txn_lock::queue::event::EventQueue;
use txn_lock::Error;

#[test]
#[should_panic(expected = "capacity must be positive")]
fn zero_capacity_is_invalid() {
    let _ = EventQueue::<u64, ()>::new(0);
}

#[test]
fn backlog_and_capacity_are_per_transaction() {
    #[derive(Debug, PartialEq)]
    struct Event(u8);

    let queue = EventQueue::new(2);
    let other = queue.clone();
    queue.push(1, Event(1)).unwrap();
    queue.push(1, Event(2)).unwrap();
    assert_eq!(other.push(1, Event(3)), Err(Error::Saturated));
    other.push(2, Event(4)).unwrap();

    let one = other.subscribe(1).unwrap();
    assert_eq!(one.try_recv(), Ok(Event(1)));
    queue.push(1, Event(3)).unwrap();
    drop(one);
    assert_eq!(queue.commit(1).unwrap(), vec![Event(2), Event(3)]);
    assert_eq!(queue.rollback(&2).unwrap(), vec![Event(4)]);
}

#[test]
fn decisions_are_idempotent_and_cannot_be_reversed() {
    let queue = EventQueue::<u64, u8>::new(1);
    assert_eq!(queue.commit(1), Ok(vec![]));
    assert_eq!(queue.push(1, 0), Err(Error::Committed));
    assert!(matches!(queue.subscribe(1), Err(Error::Committed)));
    assert_eq!(queue.rollback(&1), Err(Error::Committed));
    assert_eq!(queue.commit(1), Ok(vec![]));

    queue.push(2, 42).unwrap();
    assert_eq!(queue.rollback(&2), Ok(vec![42]));
    assert_eq!(queue.rollback(&2), Ok(vec![]));
    assert_eq!(queue.commit(2), Err(Error::RolledBack));
    assert_eq!(queue.push(2, 0), Err(Error::RolledBack));
    assert!(matches!(queue.subscribe(2), Err(Error::RolledBack)));

    queue.push(3, 3).unwrap();
    queue.finalize(2).unwrap();
    queue.finalize(1).unwrap();
    for id in 1..=2 {
        assert_eq!(queue.commit(id), Err(Error::Outdated));
        assert_eq!(queue.rollback(&id), Err(Error::Outdated));
        assert_eq!(queue.push(id, 0), Err(Error::Outdated));
        assert!(matches!(queue.subscribe(id), Err(Error::Outdated)));
    }
    assert_eq!(queue.commit(3), Ok(vec![3]));
}

#[derive(Default)]
struct Counter(AtomicUsize);

impl Wake for Counter {
    fn wake(self: Arc<Self>) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

#[test]
fn all_matching_subscribers_wake_but_only_one_takes_an_event() {
    let queue = EventQueue::new(1);
    let mut a = queue.subscribe(1).unwrap();
    let mut b = queue.subscribe(1).unwrap();
    let mut other = queue.subscribe(2).unwrap();
    let matching = Arc::new(Counter::default());
    let unrelated = Arc::new(Counter::default());
    let waker = Waker::from(matching.clone());
    let other_waker = Waker::from(unrelated.clone());
    let cx = &mut Context::from_waker(&waker);
    let mut a = pin!(a.recv());
    let mut b = pin!(b.recv());
    let mut other = pin!(other.recv());
    assert!(a.as_mut().poll(cx).is_pending());
    assert!(b.as_mut().poll(cx).is_pending());
    assert!(other
        .as_mut()
        .poll(&mut Context::from_waker(&other_waker))
        .is_pending());

    queue.push(1, 7).unwrap();
    assert_eq!(matching.0.load(Ordering::SeqCst), 2);
    assert_eq!(unrelated.0.load(Ordering::SeqCst), 0);
    assert_eq!(a.as_mut().poll(cx), Poll::Ready(Ok(7)));
    assert!(b.as_mut().poll(cx).is_pending());
    queue.push(1, 8).unwrap();
    assert_eq!(b.as_mut().poll(cx), Poll::Ready(Ok(8)));
    assert_eq!(queue.commit(1), Ok(vec![]));
}

#[tokio::test]
async fn cancellation_after_notification_leaves_the_event_for_the_decision() {
    let queue = EventQueue::new(1);
    let mut sub = queue.subscribe(1).unwrap();
    {
        let mut waiting = pin!(sub.recv());
        assert!(futures::poll!(&mut waiting).is_pending());
        queue.push(1, "unclaimed").unwrap();
    }
    drop(sub);
    assert_eq!(queue.rollback(&1).unwrap(), vec!["unclaimed"]);
}

#[test]
fn every_terminal_path_wakes_waiters() {
    for action in 0..4 {
        let queue = EventQueue::<_, u8>::new(1);
        let mut sub = queue.subscribe(2).unwrap();
        let mut waiting = pin!(sub.recv());
        let count = Arc::new(Counter::default());
        let waker = Waker::from(count.clone());
        let cx = &mut Context::from_waker(&waker);
        assert!(waiting.as_mut().poll(cx).is_pending());
        let expected = match action {
            0 => {
                queue.commit(2).unwrap();
                Error::Committed
            }
            1 => {
                queue.rollback(&2).unwrap();
                Error::RolledBack
            }
            2 => {
                queue.finalize(2).unwrap();
                Error::Outdated
            }
            _ => {
                drop(queue);
                Error::Outdated
            }
        };
        assert_eq!(count.0.load(Ordering::SeqCst), 1);
        assert_eq!(waiting.as_mut().poll(cx), Poll::Ready(Err(expected)));
    }
}

#[test]
fn a_racing_receive_and_decision_account_for_every_event_exactly_once() {
    for commit in [true, false] {
        let queue = EventQueue::new(2);
        for id in 0..16 {
            queue.push(id, 1).unwrap();
            queue.push(id, 2).unwrap();
            let sub = queue.subscribe(id).unwrap();
            let barrier = Barrier::new(2);
            std::thread::scope(|scope| {
                let take = scope.spawn(|| {
                    barrier.wait();
                    sub.try_recv()
                });
                barrier.wait();
                let (remaining, closed) = if commit {
                    (queue.commit(id).unwrap(), Error::Committed)
                } else {
                    (queue.rollback(&id).unwrap(), Error::RolledBack)
                };
                match take.join().unwrap() {
                    Ok(event) => assert_eq!((event, remaining), (1, vec![2])),
                    Err(reason) => assert_eq!((reason, remaining), (closed, vec![1, 2])),
                }
            });
        }
    }
}

#[test]
fn a_racing_push_is_returned_or_rejected() {
    let queue = EventQueue::new(1);
    for id in 0..16 {
        let barrier = Barrier::new(2);
        std::thread::scope(|scope| {
            let push = scope.spawn(|| {
                barrier.wait();
                queue.push(id, id)
            });
            barrier.wait();
            let remaining = queue.commit(id).unwrap();
            match push.join().unwrap() {
                Ok(()) => assert_eq!(remaining, [id]),
                Err(error) => {
                    assert_eq!(error, Error::Committed);
                    assert!(remaining.is_empty());
                }
            }
        });
    }
}
