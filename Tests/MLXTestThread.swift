import Foundation
import Testing

/// Runs each test of a suite, and the nonisolated async code it awaits, on
/// ``MLXTestThread``: one dedicated thread that no other suite uses.
///
/// Swift Testing runs suites in parallel on Swift's cooperative thread pool.
/// After a full parallel run of this target has driven MLX from many pool
/// threads, a pool thread can end up computing a real Breeze generation
/// differently from the rest: on that thread the same model, prompt and seed
/// always give the same codes, but not the recorded ones (lark-vm9.13). A
/// seeded test that lands on such a thread fails its recorded codes, and a
/// test whose steps land on two different threads sees two generations
/// disagree. On its own thread, as Lark runs all MLX on its one GPU thread, a
/// suite's results do not depend on what the rest of the run did.
///
/// An unstructured `Task` started by the code under test (such as the
/// producer behind `generateStream`) does not inherit the preference, so its
/// work still runs on the pool.
struct MLXThreadTrait: SuiteTrait, TestTrait, TestScoping {
    var isRecursive: Bool { true }

    func provideScope(
        for test: Test, testCase: Test.Case?,
        performing function: @Sendable () async throws -> Void
    ) async throws {
        try await onMLXTestThread { try await function() }
    }
}

extension Trait where Self == MLXThreadTrait {
    /// Runs the suite's tests on ``MLXTestThread``.
    static var mlxThread: Self { .init() }
}

/// Runs `body`, and the nonisolated async code it calls, on ``MLXTestThread``.
/// Before macOS 15 there is no task executor preference, and `body` runs
/// where it would anyway.
func onMLXTestThread<T>(
    isolation: isolated (any Actor)? = #isolation,
    _ body: () async throws -> T
) async throws -> T {
    if #available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *) {
        return try await withTaskExecutorPreference(MLXTestThread.shared, isolation: isolation, operation: body)
    }
    return try await body()
}

/// A serial executor that runs every job, in order, on one dedicated thread.
@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)
final class MLXTestThread: TaskExecutor, SerialExecutor, @unchecked Sendable {
    // `@unchecked`: `queue` is only touched with `condition` locked.
    static let shared = MLXTestThread()

    private let condition = NSCondition()
    private var queue: [UnownedJob] = []

    private init() {
        let thread = Thread { [unowned self] in self.run() }
        thread.name = "MLXTestThread"
        thread.qualityOfService = .userInitiated
        thread.start()
    }

    func enqueue(_ job: consuming ExecutorJob) {
        let job = UnownedJob(job)
        condition.lock()
        queue.append(job)
        condition.signal()
        condition.unlock()
    }

    private func run() {
        let executor = asUnownedSerialExecutor()
        let taskExecutor = asUnownedTaskExecutor()
        while true {
            condition.lock()
            while queue.isEmpty { condition.wait() }
            let batch = queue
            queue.removeAll(keepingCapacity: true)
            condition.unlock()
            // The thread has no run loop, so drain autoreleased objects after every job.
            for job in batch {
                autoreleasepool { job.runSynchronously(isolatedTo: executor, taskExecutor: taskExecutor) }
            }
        }
    }
}
