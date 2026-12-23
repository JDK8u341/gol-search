// A completion fence, not a polling loop. The owning, device-local workspace
// serializes access; reset before release or replacing the owning stream.
#pragma once
namespace golx::cuda::detail {
template<class Api> struct StreamParking {
    using Event = typename Api::Event;
    using Stream = typename Api::Stream;
    using Error = typename Api::Error;
    Event event{};
    Error wait(Stream stream, bool park) {
        if (!park) return Api::stream_sync(stream);
        auto drain_and_fail = [&](Error first_error) {
            // An event-management error is not a certificate that the stream
            // has finished. Drain outstanding DMA before the caller falls back.
            (void)Api::stream_sync(stream);
            return first_error;
        };
        if (event==Event{}) {
            Event e{};
            const auto err=Api::create(e);
            if (err!=Api::success) return drain_and_fail(err);
            event=e;
        }
        auto err=Api::record(event,stream);
        if (err!=Api::success) return drain_and_fail(err);
        err=Api::event_sync(event);
        if (err!=Api::success) return drain_and_fail(err);
        return Api::success;
    }
    void reset() {
        if (event!=Event{}) { Api::destroy(event); event=Event{}; }
    }
};
} // namespace golx::cuda::detail
