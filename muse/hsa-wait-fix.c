// g0lden: stops a busy loop in ROCr 7.2 (libhsa-runtime64), which kept one CPU core at ~95% during every GPU run.
//
// Runtime::AsyncEventsLoop waits on several KFD events and passes the last "age" it saw of each one. It removes duplicate events
// from its list without moving the ages along, so on the next turn an entry no longer matches its event and its age is reset
// to 1. The kernel sees an old age and returns at once, forever.
//
// This wraps that one ioctl. When ROCr passes the reset age (1), the last age the kernel reported to this thread is used instead.
// ROCr reads all signal values between two waits, so an event that fired in between has a newer age and the wait still returns at
// once: no wake-up is lost. Sleeps are capped at 50 ms as a second guard; ROCr treats a timeout like any other return.
//
// Build: cc -O2 -shared -fPIC -o libg0-hsawait.so hsa-wait-fix.c      Use: LD_PRELOAD=.../libg0-hsawait.so
#define _GNU_SOURCE
#include <stdarg.h>
#include <stdint.h>
#include <sys/syscall.h>
#include <unistd.h>

struct wait_args { uint64_t events_ptr; uint32_t num_events, wait_for_all, timeout, wait_result; };  // kfd_ioctl_wait_events_args
struct event_data { uint64_t last_age, payload[3], ext; uint32_t event_id, pad; };                     // kfd_event_data
_Static_assert(sizeof(struct wait_args) == 24 && sizeof(struct event_data) == 48, "KFD ABI");

#define KFD_WAIT_EVENTS 0xc0184b0cu  // _IOWR('K', 0x0C, struct kfd_ioctl_wait_events_args)
#define SLOTS           4096         // KFD_SIGNAL_EVENT_LIMIT
#define MAX_SLEEP_MS    50

static __thread uint64_t seen[SLOTS];

int ioctl(int fd, unsigned long request, ...) {
    va_list ap;
    va_start(ap, request);
    void * arg = va_arg(ap, void *);
    va_end(ap);
    if ((uint32_t) request != KFD_WAIT_EVENTS || arg == 0) {
        return (int) syscall(SYS_ioctl, fd, request, arg);
    }
    struct wait_args * w = arg;
    struct event_data * ev = (struct event_data *) (uintptr_t) w->events_ptr;
    if (w->num_events < 2 || w->wait_for_all) {  // only the async event thread waits on several events
        return (int) syscall(SYS_ioctl, fd, request, arg);
    }
    for (uint32_t i = 0; i < w->num_events; ++i) {
        const uint32_t id = ev[i].event_id;
        if (id < SLOTS && ev[i].last_age == 1 && seen[id]) ev[i].last_age = seen[id];
    }
    if (w->timeout > MAX_SLEEP_MS) w->timeout = MAX_SLEEP_MS;
    const int rc = (int) syscall(SYS_ioctl, fd, request, arg);
    if (rc == 0) {
        for (uint32_t i = 0; i < w->num_events; ++i) {
            if (ev[i].event_id < SLOTS) seen[ev[i].event_id] = ev[i].last_age;
        }
    }
    return rc;
}
