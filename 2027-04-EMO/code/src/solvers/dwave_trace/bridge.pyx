# Alice bridge, appended to the upstream Cython wrappers in an isolated build.
import threading
_observers = threading.local()

cdef extern from "trace_support.hpp" namespace "alice_trace":
    ctypedef void (*Observer)(long long, const int*, int, double, int,
                             unsigned long long, unsigned long long, unsigned long long, unsigned long long) noexcept
    void begin(Observer, bint) noexcept
    void end() noexcept
    void report_full "alice_trace::full"(const vector[int]&, double) noexcept
    cdef cppclass Sink:
        Observer callback
        unsigned long long full
        unsigned long long incremental
        unsigned long long cache_hits
        unsigned long long reporting
    Sink sink

cdef void observe_native(long long step, const int* state, int size, double energy, int kind,
                         unsigned long long full, unsigned long long incremental,
                         unsigned long long cache_hits, unsigned long long reporting) noexcept with gil:
    try:
        _observers.function(step, [state[i] for i in range(size)], energy, kind,
                            int(full), int(incremental), int(cache_hits), int(reporting))
    except BaseException as error:
        _observers.error = error
        end()

def start_trace(function, evaluated=False):
    if sink.callback != NULL:
        raise RuntimeError("Nested native traces are not supported.")
    _observers.function = function
    _observers.error = None
    begin(observe_native, evaluated)

def finish_trace():
    counts = (int(sink.full), int(sink.incremental), int(sink.cache_hits), int(sink.reporting))
    end()
    _observers.function = None
    error = _observers.error
    _observers.error = None
    if error is not None:
        raise error
    return counts

def record_python_full(samples, energies, spin=False):
    """Observe the frontend's actual freshly computed initial/final energies."""
    cdef vector[int] state
    if sink.callback == NULL:
        return
    for sample, energy in zip(samples, energies):
        state.clear()
        for value in sample:
            state.push_back((int(value)+1)//2 if spin else int(value))
        report_full(state, float(energy))
