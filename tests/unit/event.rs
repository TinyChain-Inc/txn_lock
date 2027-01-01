use std::cell::RefCell;
use std::future::Future;
use std::pin::pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Wake, Waker};

use futures::FutureExt;

use super::{Error, EventQueue, State};

// Inject exactly between the empty check and polling the notification.
tokio::task_local! {
    static BEFORE_WAIT: RefCell<Option<Box<dyn FnOnce()>>>;
}

pub(super) fn before_wait() {
    let _ = BEFORE_WAIT.try_with(|hook| {
        if let Some(hook) = hook.take() {
            hook();
        }
    });
}

#[tokio::test]
async fn a_change_between_the_check_and_the_wait_is_observed() {
    for (action, expected) in [
        (0, Ok(7)),
        (1, Err(Error::Committed)),
        (2, Err(Error::RolledBack)),
        (3, Err(Error::Outdated)),
        (4, Err(Error::Outdated)),
    ] {
        let queue = EventQueue::new(1);
        let mut subscriber = queue.subscribe(3).unwrap();
        // Keep another handle alive except for the final-owner case.
        let _keep = (action != 4).then(|| queue.clone());
        BEFORE_WAIT
            .scope(
                RefCell::new(Some(Box::new(move || match action {
                    0 => queue.push(3, 7).unwrap(),
                    1 => assert!(queue.commit(3).unwrap().is_empty()),
                    2 => assert!(queue.rollback(&3).unwrap().is_empty()),
                    3 => queue.finalize(3).unwrap(),
                    _ => drop(queue),
                }))),
                async {
                    assert_eq!(subscriber.recv().now_or_never(), Some(expected));
                },
            )
            .await;
    }
}

struct CheckWake {
    state: Arc<Mutex<State<u64, ()>>>,
    unlocked: AtomicBool,
}

impl Wake for CheckWake {
    fn wake(self: Arc<Self>) {
        self.unlocked
            .store(self.state.try_lock().is_ok(), Ordering::SeqCst);
    }
}

#[test]
fn waking_a_subscriber_releases_the_mutex_first() {
    for action in 0..4 {
        let queue = EventQueue::new(1);
        let mut subscriber = queue.subscribe(3).unwrap();
        let check = Arc::new(CheckWake {
            state: subscriber.state.upgrade().unwrap(),
            unlocked: AtomicBool::new(false),
        });
        let mut waiting = pin!(subscriber.recv());
        let waker = Waker::from(check.clone());
        assert!(waiting
            .as_mut()
            .poll(&mut Context::from_waker(&waker))
            .is_pending());
        match action {
            0 => queue.push(3, ()).unwrap(),
            1 => assert!(queue.commit(3).unwrap().is_empty()),
            2 => assert!(queue.rollback(&3).unwrap().is_empty()),
            _ => queue.finalize(3).unwrap(),
        }
        assert!(check.unlocked.load(Ordering::SeqCst));
    }
}

#[test]
fn an_in_flight_state_reference_does_not_keep_a_queue_open() {
    let queue = EventQueue::new(1);
    let clone = queue.clone();
    let mut empty = queue.subscribe(1).unwrap();
    let buffered = queue.subscribe(2).unwrap();
    let committed = queue.subscribe(3).unwrap();
    // A consumer can be descheduled immediately after Weak::upgrade.
    let check = Arc::new(CheckWake {
        state: empty.state.upgrade().unwrap(),
        unlocked: AtomicBool::new(false),
    });
    let waker = Waker::from(check.clone());
    let cx = &mut Context::from_waker(&waker);
    let mut waiting = pin!(empty.recv());
    assert!(waiting.as_mut().poll(cx).is_pending());
    drop(queue);
    clone.push(2, ()).unwrap();
    clone.commit(3).unwrap();
    assert_eq!(committed.try_recv(), Err(Error::Committed));
    drop(clone);
    assert!(check.unlocked.load(Ordering::SeqCst));
    assert!(check.state.lock().unwrap().entries.is_empty());
    assert_eq!(buffered.try_recv(), Err(Error::Outdated));
    assert_eq!(committed.try_recv(), Err(Error::Outdated));
    assert_eq!(waiting.as_mut().poll(cx), Poll::Ready(Err(Error::Outdated)));
}

#[tokio::test]
async fn cancelled_and_dropped_subscriptions_release_empty_entries() {
    let queue = EventQueue::<_, ()>::new(1);
    let keep = queue.subscribe(4).unwrap();
    let mut sub = queue.subscribe(4).unwrap();
    let task = tokio::spawn(async move { sub.recv().await });
    tokio::task::yield_now().await;
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    queue.push(4, ()).unwrap();
    keep.try_recv().unwrap();
    drop(keep);
    for id in 0..100 {
        drop(queue.subscribe(id).unwrap());
    }
    assert!(queue.owner.state.lock().unwrap().entries.is_empty());
}

#[test]
fn finalization_releases_only_covered_payloads() {
    let queue = EventQueue::new(1);
    let event = Arc::new(());
    for id in 1..=3 {
        queue.push(id, event.clone()).unwrap();
    }
    let subscriber = queue.subscribe(2).unwrap();
    queue.finalize(2).unwrap();
    assert_eq!(Arc::strong_count(&event), 2);
    assert_eq!(subscriber.try_recv(), Err(Error::Outdated));
    drop(queue);
    assert_eq!(Arc::strong_count(&event), 1);
}
