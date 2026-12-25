#include "sefr_boost.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <utility>

#ifdef _WIN32
#include <process.h>
#define PRISMBOOST_GETPID _getpid
#else
#include <unistd.h>
#define PRISMBOOST_GETPID getpid
#endif

namespace sefrboost {

namespace {

constexpr double kSplitNone = std::numeric_limits<double>::quiet_NaN();

// The count set by the innermost ThreadLimit alive on this thread; 0 when there is none.
int& thread_limit() {
    thread_local int limit = 0;
    return limit;
}

// Threads for the per-feature and per-row loops of a fit or a prediction. Each parallel loop
// writes its results by index, every sum still adds rows in their sequential order, and
// per-feature results are reduced in feature order, so a fit returns the same bits for any
// thread count. A ThreadLimit on the calling thread sets the count; without one,
// PRISMBOOST_NUM_THREADS does, and unset or <= 0 means all hardware threads.
int max_threads() {
    int n = thread_limit();
    if (n <= 0) {
        const char* env = std::getenv("PRISMBOOST_NUM_THREADS");
        n = env ? std::atoi(env) : 0;
    }
    if (n <= 0) {
        n = static_cast<int>(std::thread::hardware_concurrency());
    }
    return std::max(1, n);
}

// Below this many element operations a loop runs on the calling thread: starting threads costs
// tens of microseconds, which small nodes do not repay.
constexpr double kMinParallelWork = 2.0e5;

// A pool of worker threads, started on first use and kept for the life of the process (it is never
// destroyed, so interpreter exit does not wait on it). One job runs at a time: a caller that finds
// the pool busy, or a call made from inside a job, runs its tasks on its own thread instead. A child
// process after fork() starts a new pool, as the parent's threads do not exist there.
class ThreadPool {
public:
    explicit ThreadPool(int workers) {
        for (int i = 0; i < workers; ++i) {
            std::thread(&ThreadPool::work, this).detach();
        }
        size_ = workers;
    }

    int size() const { return size_; }

    // Runs f(t) for t in [0, n_tasks) on the caller and up to `helpers` workers. Returns false,
    // without running anything, when the pool is busy with another caller's job.
    bool run(int n_tasks, int helpers, const std::function<void(int)>& f) {
        std::unique_lock<std::mutex> job_lock(job_mutex_, std::try_to_lock);
        if (!job_lock.owns_lock()) {
            return false;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            job_ = &f;
            n_tasks_ = n_tasks;
            next_.store(0);
            done_ = 0;
            slots_ = helpers;
            ++generation_;
        }
        wake_.notify_all();
        in_job() = true;
        int mine = 0;
        for (int t = next_.fetch_add(1); t < n_tasks; t = next_.fetch_add(1)) {
            f(t);
            ++mine;
        }
        in_job() = false;
        std::unique_lock<std::mutex> lock(mutex_);
        done_ += mine;
        finished_.wait(lock, [&] { return done_ >= n_tasks_ && running_ == 0; });
        job_ = nullptr;
        return true;
    }

    static bool& in_job() {
        thread_local bool flag = false;
        return flag;
    }

private:
    void work() {
        unsigned long long seen = 0;
        for (;;) {
            std::unique_lock<std::mutex> lock(mutex_);
            wake_.wait(lock, [&] { return generation_ != seen; });
            seen = generation_;
            if (job_ == nullptr || slots_ <= 0) {
                continue;
            }
            --slots_;
            ++running_;
            const std::function<void(int)>* f = job_;
            const int n_tasks = n_tasks_;
            lock.unlock();
            in_job() = true;
            int mine = 0;
            for (int t = next_.fetch_add(1); t < n_tasks; t = next_.fetch_add(1)) {
                (*f)(t);
                ++mine;
            }
            in_job() = false;
            lock.lock();
            done_ += mine;
            --running_;
            if (done_ >= n_tasks_ && running_ == 0) {
                finished_.notify_all();
            }
        }
    }

    int size_ = 0;
    std::mutex job_mutex_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::condition_variable finished_;
    const std::function<void(int)>* job_ = nullptr;
    int n_tasks_ = 0;
    std::atomic<int> next_{0};
    int done_ = 0;
    int slots_ = 0;
    int running_ = 0;
    unsigned long long generation_ = 0;
};

ThreadPool& pool() {
    static std::mutex create_mutex;
    static ThreadPool* instance = nullptr;
    static long owner = 0;
    std::lock_guard<std::mutex> lock(create_mutex);
    if (instance == nullptr || owner != static_cast<long>(PRISMBOOST_GETPID())) {
        const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
        instance = new ThreadPool(hw - 1);
        owner = static_cast<long>(PRISMBOOST_GETPID());
    }
    return *instance;
}

// Run f(t) for every t in [0, n_tasks), on up to max_threads() threads when `work` is large enough.
// f must not throw.
template <class F>
void parallel_tasks(int n_tasks, double work, F&& f) {
    int threads = std::min(max_threads(), n_tasks);
    if (work < kMinParallelWork || ThreadPool::in_job()) {
        threads = 1;
    }
    if (threads > 1) {
        ThreadPool& p = pool();
        const std::function<void(int)> task = [&f](int t) { f(t); };
        if (p.run(n_tasks, std::min(threads - 1, p.size()), task)) {
            return;
        }
    }
    for (int t = 0; t < n_tasks; ++t) {
        f(t);
    }
}

// Positions 0..n-1 ordered by `values`, ties kept in position order: the order a stable sort by
// `<` gives (-0.0 and +0.0 compare equal, as with `<`). Values must not be NaN. An LSD radix sort
// on order-preserving 64-bit keys, 11 bits per pass; passes in which every key has the same digit
// are skipped, which is common for columns with few distinct values. Small inputs use std::sort on
// (value, position) pairs, which gives the same order.
void stable_order(const double* values, int n, std::vector<int>& order) {
    order.resize(static_cast<size_t>(n));
    if (n < 2048) {
        std::vector<std::pair<double, int>> v(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            v[static_cast<size_t>(i)] = {values[i], i};
        }
        std::sort(v.begin(), v.end());
        for (int i = 0; i < n; ++i) {
            order[static_cast<size_t>(i)] = v[static_cast<size_t>(i)].second;
        }
        return;
    }
    constexpr int kBits = 11;
    constexpr int kBuckets = 1 << kBits;
    constexpr int kPasses = 6;
    std::vector<uint64_t> key(static_cast<size_t>(n));
    std::vector<uint64_t> key_tmp(static_cast<size_t>(n));
    std::vector<int> pos_tmp(static_cast<size_t>(n));
    std::vector<int> count(static_cast<size_t>(kPasses) * kBuckets, 0);
    for (int i = 0; i < n; ++i) {
        double v = values[i];
        if (v == 0.0) {
            v = 0.0;
        }
        uint64_t b;
        std::memcpy(&b, &v, sizeof(b));
        b = (b >> 63) ? ~b : (b | 0x8000000000000000ULL);
        key[static_cast<size_t>(i)] = b;
        order[static_cast<size_t>(i)] = i;
        for (int pass = 0; pass < kPasses; ++pass) {
            ++count[static_cast<size_t>(pass) * kBuckets + ((b >> (pass * kBits)) & (kBuckets - 1))];
        }
    }
    for (int pass = 0; pass < kPasses; ++pass) {
        int* c = count.data() + static_cast<size_t>(pass) * kBuckets;
        const int shift = pass * kBits;
        if (c[(key[0] >> shift) & (kBuckets - 1)] == n) {
            continue;
        }
        int sum = 0;
        for (int d = 0; d < kBuckets; ++d) {
            const int k = c[d];
            c[d] = sum;
            sum += k;
        }
        for (int i = 0; i < n; ++i) {
            const uint64_t b = key[static_cast<size_t>(i)];
            const int dst = c[(b >> shift) & (kBuckets - 1)]++;
            key_tmp[static_cast<size_t>(dst)] = b;
            pos_tmp[static_cast<size_t>(dst)] = order[static_cast<size_t>(i)];
        }
        key.swap(key_tmp);
        order.swap(pos_tmp);
    }
}

// [begin, end) of chunk c when [0, n) is cut into `chunks` near-equal pieces.
std::pair<int, int> chunk_range(int n, int chunks, int c) {
    const long long b = static_cast<long long>(n) * c / chunks;
    const long long e = static_cast<long long>(n) * (c + 1) / chunks;
    return {static_cast<int>(b), static_cast<int>(e)};
}

// Chunk counts for loops over rows (`n` items) and over features (`p` items).
int row_chunks(int n) {
    return std::max(1, std::min(4 * max_threads(), n / 4096 + 1));
}

int feature_blocks(int p) {
    return std::max(1, std::min(max_threads(), p));
}

double clip(double x, double lo, double hi) {
    return std::max(lo, std::min(hi, x));
}

// Tracks the validation loss per stage and decides when to stop. `best` is a stage count, so 0
// means no stage has produced a finite loss yet.
class EarlyStopper {
public:
    EarlyStopper(int rounds, double budget_seconds)
        : rounds_(rounds),
          budget_(budget_seconds),
          start_(std::chrono::steady_clock::now()) {}

    bool update(double loss, int stages) {
        losses_.push_back(loss);
        if (loss < best_loss_) {
            best_loss_ = loss;
            best_ = stages;
        }
        return (rounds_ > 0 && stages - best_ >= rounds_) || out_of_time();
    }

    // For a fit with no validation data: the budget is then the only reason to stop early.
    bool out_of_time() const {
        if (budget_ <= 0.0) {
            return false;
        }
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start_;
        return elapsed.count() >= budget_;
    }

    // Truncate `trees` to the best stage when early stopping is on, record the losses on the
    // model, and return the number of stages kept.
    int finish(std::vector<Tree>& trees, int trees_per_stage, std::vector<double>& losses_out) {
        losses_out = losses_;
        const int fitted = static_cast<int>(trees.size()) / trees_per_stage;
        if (rounds_ <= 0 || best_ == 0) {
            return fitted;
        }
        trees.resize(static_cast<size_t>(best_) * static_cast<size_t>(trees_per_stage));
        return best_;
    }

private:
    int rounds_;
    double budget_;
    std::chrono::steady_clock::time_point start_;
    int best_ = 0;
    double best_loss_ = std::numeric_limits<double>::infinity();
    std::vector<double> losses_;
};

bool has_validation(const ValidationSet& validation) {
    return validation.X != nullptr && validation.n_samples > 0;
}

void add_tree_scores(
    const Tree& tree,
    const ValidationSet& validation,
    int n_features,
    double scale,
    std::vector<double>& F
) {
    const std::vector<double> pred = predict_tree(tree, validation.X, validation.n_samples, n_features);
    for (int i = 0; i < validation.n_samples; ++i) {
        F[static_cast<size_t>(i)] += scale * pred[static_cast<size_t>(i)];
    }
}

// Mean log loss over rows with a known class, using the probabilities `predict_proba` returns.
double binary_log_loss(const std::vector<double>& F, const int64_t* y_idx) {
    double total = 0.0;
    int count = 0;
    for (size_t i = 0; i < F.size(); ++i) {
        if (y_idx[i] < 0) {
            continue;
        }
        const double p = clip(1.0 / (1.0 + std::exp(-F[i])), 1e-10, 1.0 - 1e-10);
        total -= std::log(y_idx[i] == 1 ? p : 1.0 - p);
        ++count;
    }
    return total / static_cast<double>(count);
}

// `F` is row-major `(n_samples, n_classes)`; probabilities match `predict_proba`.
double multiclass_log_loss(const std::vector<double>& F, int n_classes, const int64_t* y_idx) {
    const size_t K = static_cast<size_t>(n_classes);
    const size_t n = F.size() / K;
    std::vector<double> proba(K);
    double total = 0.0;
    int count = 0;
    for (size_t i = 0; i < n; ++i) {
        if (y_idx[i] < 0) {
            continue;
        }
        const double* row = F.data() + i * K;
        const double fmax = *std::max_element(row, row + K);
        double denom = 0.0;
        for (size_t k = 0; k < K; ++k) {
            proba[k] = std::exp(row[k] - fmax);
            denom += proba[k];
        }
        double renorm = 0.0;
        for (size_t k = 0; k < K; ++k) {
            proba[k] = clip(proba[k] / denom, 1e-10, 1.0 - 1e-10);
            renorm += proba[k];
        }
        total -= std::log(proba[static_cast<size_t>(y_idx[i])] / renorm);
        ++count;
    }
    return total / static_cast<double>(count);
}

double squared_error(const std::vector<double>& F, const double* y) {
    double total = 0.0;
    for (size_t i = 0; i < F.size(); ++i) {
        const double d = y[i] - F[i];
        total += d * d;
    }
    return total / static_cast<double>(F.size());
}

void check_validation_classes(const ValidationSet& validation, int n_classes) {
    if (!has_validation(validation)) {
        return;
    }
    bool any_known = false;
    for (int i = 0; i < validation.n_samples; ++i) {
        if (validation.y_idx[i] >= n_classes) {
            throw std::invalid_argument("validation labels must be less than the number of classes");
        }
        any_known = any_known || validation.y_idx[i] >= 0;
    }
    if (!any_known) {
        throw std::invalid_argument("validation set has no rows with a class seen in training");
    }
}

void sanitize_coef(std::vector<double>& coef) {
    for (double& c : coef) {
        if (!std::isfinite(c)) {
            c = 0.0;
        }
        c = clip(c, -1e4, 1e4);
    }
}

double dot_row(const double* x, const std::vector<double>& coef, int p) {
    double s = 0.0;
    for (int j = 0; j < p; ++j) {
        s += x[j] * coef[static_cast<size_t>(j)];
    }
    return s;
}

std::vector<int> axis_feature_subset(int n_features, std::mt19937& rng) {
    int k = std::max(1, static_cast<int>(std::sqrt(static_cast<double>(n_features))));
    k = std::min(k, n_features);
    std::vector<int> all(static_cast<size_t>(n_features));
    std::iota(all.begin(), all.end(), 0);
    std::shuffle(all.begin(), all.end(), rng);
    all.resize(static_cast<size_t>(k));
    return all;
}

// Zero the columns of the row-major `X_fit` (n x p) whose weighted correlation with `r` stays
// below `min_t` as a t-statistic, `|corr| sqrt(n_eff - 2) / sqrt(1 - corr^2)` with
// `n_eff = (sum w)^2 / sum w^2`. Only columns flagged in `active` are candidates; the one with
// the largest t is always kept. A zeroed column gets SEFR weight 0, as a constant one does.
// Mirrors `_screened_feature_mask` in prism_boost.py.
void screen_features(
    std::vector<double>& X_fit,
    int n,
    int p,
    const std::vector<char>& active,
    const double* r,
    const double* w,
    double min_t
) {
    double sw = 0.0;
    double sww = 0.0;
    double swr = 0.0;
    for (int i = 0; i < n; ++i) {
        const double wi = w[i];
        sw += wi;
        sww += wi * wi;
        swr += wi * r[i];
    }
    std::vector<double> mean(static_cast<size_t>(p), 0.0);
    const int blocks = feature_blocks(p);
    const double work = static_cast<double>(n) * static_cast<double>(p);
    parallel_tasks(blocks, work, [&](int b) {
        const auto [j0, j1] = chunk_range(p, blocks, b);
        for (int i = 0; i < n; ++i) {
            const double wi = w[i];
            const double* row = X_fit.data() + static_cast<size_t>(i) * static_cast<size_t>(p);
            for (int j = j0; j < j1; ++j) {
                mean[static_cast<size_t>(j)] += wi * row[j];
            }
        }
    });
    if (sw <= 0.0) {
        return;
    }
    const double r_mean = swr / sw;
    for (double& m : mean) {
        m /= sw;
    }

    std::vector<double> vx(static_cast<size_t>(p), 0.0);
    std::vector<double> cov(static_cast<size_t>(p), 0.0);
    double vr = 0.0;
    for (int i = 0; i < n; ++i) {
        const double wi = w[i];
        const double rc = r[i] - r_mean;
        vr += wi * rc * rc;
    }
    parallel_tasks(blocks, work, [&](int b) {
        const auto [j0, j1] = chunk_range(p, blocks, b);
        for (int i = 0; i < n; ++i) {
            const double wi = w[i];
            const double rc = r[i] - r_mean;
            const double* row = X_fit.data() + static_cast<size_t>(i) * static_cast<size_t>(p);
            for (int j = j0; j < j1; ++j) {
                const double xc = row[j] - mean[static_cast<size_t>(j)];
                vx[static_cast<size_t>(j)] += wi * xc * xc;
                cov[static_cast<size_t>(j)] += wi * rc * xc;
            }
        }
    });

    const double n_eff = sw * sw / std::max(sww, 1e-300);
    const double dof = std::sqrt(std::max(n_eff - 2.0, 1.0));
    std::vector<char> keep(static_cast<size_t>(p), 0);
    bool any_kept = false;
    int best_j = -1;
    double best_t = -1.0;
    for (int j = 0; j < p; ++j) {
        if (!active[static_cast<size_t>(j)]) {
            continue;
        }
        double t = 0.0;
        if (vx[static_cast<size_t>(j)] > 0.0) {
            const double corr = clip(
                cov[static_cast<size_t>(j)] /
                    std::sqrt(std::max(vx[static_cast<size_t>(j)] * vr, 1e-300)),
                -0.999999,
                0.999999
            );
            t = std::abs(corr) * dof / std::sqrt(1.0 - corr * corr);
        }
        if (t > best_t) {
            best_t = t;
            best_j = j;
        }
        if (t >= min_t) {
            keep[static_cast<size_t>(j)] = 1;
            any_kept = true;
        }
    }
    if (best_j < 0) {
        return;
    }
    if (!any_kept) {
        keep[static_cast<size_t>(best_j)] = 1;
    }
    const int chunks = row_chunks(n);
    parallel_tasks(chunks, work, [&](int c) {
        const auto [i0, i1] = chunk_range(n, chunks, c);
        for (int j = 0; j < p; ++j) {
            if (active[static_cast<size_t>(j)] && !keep[static_cast<size_t>(j)]) {
                for (int i = i0; i < i1; ++i) {
                    X_fit[static_cast<size_t>(i) * static_cast<size_t>(p) + static_cast<size_t>(j)] = 0.0;
                }
            }
        }
    });
}

// Best axis-aligned split over the node rows `rows` of the full row-major X (n_total x p), with the
// node's residuals, weights and hessians in node order. Each feature sorts (value, position)
// pairs, which orders ties by position exactly as a stable sort of the positions does, and the
// features run in parallel; the best is taken in feature order, so the result equals the old
// sequential search on a node-local copy of X.
std::tuple<int, double, double> axis_split_rows(
    const double* X,
    int p,
    const int* rows,
    int n,
    const double* residuals,
    const double* sample_weight,
    const double* hessian,
    int min_samples_leaf,
    const int* feature_indices,
    int n_features_subset,
    double reg_lambda
) {
    const int msl = std::max(1, min_samples_leaf);
    if (n < 2 * msl) {
        return {-1, 0.0, -std::numeric_limits<double>::infinity()};
    }

    const int p_use = feature_indices ? n_features_subset : p;
    double g_total = 0.0;
    double h_total = 0.0;
    for (int i = 0; i < n; ++i) {
        g_total += sample_weight[i] * residuals[i];
        h_total += sample_weight[i] * hessian[i];
    }
    h_total += reg_lambda + kEps;

    std::vector<double> f_gain(static_cast<size_t>(p_use), -std::numeric_limits<double>::infinity());
    std::vector<double> f_thr(static_cast<size_t>(p_use), 0.0);
    const double work = static_cast<double>(n) * static_cast<double>(p_use) * 20.0;
    parallel_tasks(p_use, work, [&](int fj) {
        const int col = feature_indices ? feature_indices[fj] : fj;
        std::vector<double> col_v(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            col_v[static_cast<size_t>(i)] =
                X[static_cast<size_t>(rows[i]) * static_cast<size_t>(p) + static_cast<size_t>(col)];
        }
        std::vector<int> order;
        stable_order(col_v.data(), n, order);

        std::vector<double> gr(static_cast<size_t>(n));
        std::vector<double> gh(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            const int idx = order[static_cast<size_t>(i)];
            gr[static_cast<size_t>(i)] = sample_weight[idx] * residuals[idx];
            gh[static_cast<size_t>(i)] = sample_weight[idx] * hessian[idx];
        }

        double best_gain = -std::numeric_limits<double>::infinity();
        double best_thr = 0.0;
        double cum_g = 0.0;
        double cum_h = 0.0;
        for (int i = 0; i < n - 1; ++i) {
            cum_g += gr[static_cast<size_t>(i)];
            cum_h += gh[static_cast<size_t>(i)];
            const int n_left = i + 1;
            const int n_right = n - n_left;
            if (n_left < msl || n_right < msl) {
                continue;
            }
            const double va = col_v[static_cast<size_t>(order[static_cast<size_t>(i)])];
            const double vb = col_v[static_cast<size_t>(order[static_cast<size_t>(i + 1)])];
            if (!(va < vb)) {
                continue;
            }
            const double g_left = cum_g;
            const double h_left = cum_h + reg_lambda + kEps;
            const double g_right = g_total - g_left;
            const double h_right = h_total - cum_h + kEps;
            const double gain =
                (g_left * g_left) / h_left + (g_right * g_right) / h_right -
                (g_total * g_total) / h_total;
            if (std::isfinite(gain) && gain > best_gain) {
                best_gain = gain;
                best_thr = 0.5 * (va + vb);
            }
        }
        f_gain[static_cast<size_t>(fj)] = best_gain;
        f_thr[static_cast<size_t>(fj)] = best_thr;
    });

    int best_j = -1;
    double best_thr = 0.0;
    double best_gain = -std::numeric_limits<double>::infinity();
    for (int fj = 0; fj < p_use; ++fj) {
        if (f_gain[static_cast<size_t>(fj)] > best_gain) {
            best_gain = f_gain[static_cast<size_t>(fj)];
            best_thr = f_thr[static_cast<size_t>(fj)];
            best_j = feature_indices ? feature_indices[fj] : fj;
        }
    }
    if (best_j < 0 || !(best_gain > 0.0)) {
        return {-1, 0.0, best_gain};
    }
    return {best_j, best_thr, best_gain};
}

}  // namespace

SplitMode parse_split_mode(const std::string& mode) {
    if (mode == "sefr_only") {
        return SplitMode::SefrOnly;
    }
    if (mode == "axis_fallback") {
        return SplitMode::AxisFallback;
    }
    if (mode == "hybrid_sampled") {
        return SplitMode::HybridSampled;
    }
    if (mode == "hybrid") {
        return SplitMode::Hybrid;
    }
    throw std::invalid_argument("split_mode must be one of sefr_only, axis_fallback, hybrid_sampled, hybrid");
}

double newton_leaf_value(
    const double* residuals,
    const double* p,
    const double* weights,
    int n,
    double reg_lambda
) {
    double num = 0.0;
    double den = 0.0;
    for (int i = 0; i < n; ++i) {
        double h = std::max(p[i] * (1.0 - p[i]), 1e-10);
        num += weights[i] * residuals[i];
        den += weights[i] * h;
    }
    den += reg_lambda;
    den += 1e-10;
    return clip(num / den, -kMaxNewtonLeaf, kMaxNewtonLeaf);
}

double mse_leaf_value(
    const double* residuals,
    const double* weights,
    int n,
    double reg_lambda
) {
    double num = 0.0;
    double den = 0.0;
    for (int i = 0; i < n; ++i) {
        num += weights[i] * residuals[i];
        den += weights[i];
    }
    den += reg_lambda;
    den += 1e-10;
    return num / den;
}

void fit_sefr_linear(
    const double* X,
    int n,
    int p,
    const int* y_bin,
    const double* sample_weight,
    std::vector<double>& coef_out,
    double& intercept_out
) {
    coef_out.assign(static_cast<size_t>(p), 0.0);
    std::vector<double> avg_pos(static_cast<size_t>(p), 0.0);
    std::vector<double> avg_neg(static_cast<size_t>(p), 0.0);
    double w_pos = 0.0;
    double w_neg = 0.0;

    for (int i = 0; i < n; ++i) {
        if (y_bin[i] == 1) {
            w_pos += sample_weight[i];
        } else {
            w_neg += sample_weight[i];
        }
    }
    const int blocks = feature_blocks(p);
    const double work = static_cast<double>(n) * static_cast<double>(p);
    parallel_tasks(blocks, work, [&](int b) {
        const auto [j0, j1] = chunk_range(p, blocks, b);
        for (int i = 0; i < n; ++i) {
            const double* row = X + static_cast<size_t>(i) * static_cast<size_t>(p);
            const double w = sample_weight[i];
            double* avg = y_bin[i] == 1 ? avg_pos.data() : avg_neg.data();
            for (int j = j0; j < j1; ++j) {
                avg[j] += w * row[j];
            }
        }
    });

    if (w_pos <= 0.0 || w_neg <= 0.0) {
        throw std::runtime_error("SEFR requires both classes present");
    }

    for (int j = 0; j < p; ++j) {
        avg_pos[static_cast<size_t>(j)] /= w_pos;
        avg_neg[static_cast<size_t>(j)] /= w_neg;
        const double denom = avg_pos[static_cast<size_t>(j)] + avg_neg[static_cast<size_t>(j)] + 1e-7;
        coef_out[static_cast<size_t>(j)] =
            (avg_pos[static_cast<size_t>(j)] - avg_neg[static_cast<size_t>(j)]) / denom;
    }

    double pos_score_sum = 0.0;
    double neg_score_sum = 0.0;
    int pos_count = 0;
    int neg_count = 0;
    std::vector<double> scores(static_cast<size_t>(n));
    const int chunks = row_chunks(n);
    parallel_tasks(chunks, work, [&](int c) {
        const auto [i0, i1] = chunk_range(n, chunks, c);
        for (int i = i0; i < i1; ++i) {
            scores[static_cast<size_t>(i)] =
                dot_row(X + static_cast<size_t>(i) * static_cast<size_t>(p), coef_out, p);
        }
    });
    for (int i = 0; i < n; ++i) {
        const double score = scores[static_cast<size_t>(i)];
        if (y_bin[i] == 1) {
            pos_score_sum += sample_weight[i] * score;
            ++pos_count;
        } else {
            neg_score_sum += sample_weight[i] * score;
            ++neg_count;
        }
    }
    const double pos_score_avg = pos_score_sum / w_pos;
    const double neg_score_avg = neg_score_sum / w_neg;
    const double bias =
        (static_cast<double>(neg_count) * pos_score_avg + static_cast<double>(pos_count) * neg_score_avg) /
        static_cast<double>(neg_count + pos_count);
    intercept_out = -bias;
}

std::pair<double, double> best_split_threshold(
    const double* proj,
    const double* residuals,
    const double* sample_weight,
    const double* hessian,
    int n,
    int min_samples_leaf,
    double reg_lambda
) {
    const int msl = std::max(1, min_samples_leaf);
    if (n < 2 * msl) {
        return {kSplitNone, -std::numeric_limits<double>::infinity()};
    }

    std::vector<int> order;
    stable_order(proj, n, order);

    std::vector<double> gr(static_cast<size_t>(n));
    std::vector<double> gh(static_cast<size_t>(n));
    double g_total = 0.0;
    double h_total = 0.0;
    for (int i = 0; i < n; ++i) {
        const int idx = order[static_cast<size_t>(i)];
        gr[static_cast<size_t>(i)] = sample_weight[idx] * residuals[idx];
        gh[static_cast<size_t>(i)] = sample_weight[idx] * hessian[idx];
        g_total += gr[static_cast<size_t>(i)];
        h_total += gh[static_cast<size_t>(i)];
    }
    h_total += reg_lambda + kEps;

    int best = -1;
    double best_gain = -std::numeric_limits<double>::infinity();
    double cum_g = 0.0;
    double cum_h = 0.0;
    for (int i = 0; i < n - 1; ++i) {
        cum_g += gr[static_cast<size_t>(i)];
        cum_h += gh[static_cast<size_t>(i)];
        const int n_left = i + 1;
        const int n_right = n - n_left;
        if (n_left < msl || n_right < msl) {
            continue;
        }
        const int idx_a = order[static_cast<size_t>(i)];
        const int idx_b = order[static_cast<size_t>(i + 1)];
        if (!(proj[idx_a] < proj[idx_b])) {
            continue;
        }
        const double g_left = cum_g;
        const double h_left = cum_h + reg_lambda + kEps;
        const double g_right = g_total - g_left;
        const double h_right = h_total - cum_h + kEps;
        const double gain =
            (g_left * g_left) / h_left + (g_right * g_right) / h_right -
            (g_total * g_total) / h_total;
        if (std::isfinite(gain) && gain > best_gain) {
            best_gain = gain;
            best = i;
        }
    }

    if (best < 0 || !(best_gain > 0.0)) {
        return {kSplitNone, best_gain};
    }
    const int idx_a = order[static_cast<size_t>(best)];
    const int idx_b = order[static_cast<size_t>(best + 1)];
    const double t = 0.5 * (proj[idx_a] + proj[idx_b]);
    return {t, best_gain};
}

std::tuple<int, double, double> best_axis_split(
    const double* X,
    int n,
    int p,
    const double* residuals,
    const double* sample_weight,
    const double* hessian,
    int min_samples_leaf,
    const int* feature_indices,
    int n_features_subset,
    double reg_lambda
) {
    std::vector<int> rows(static_cast<size_t>(std::max(n, 0)));
    std::iota(rows.begin(), rows.end(), 0);
    return axis_split_rows(
        X, p, rows.data(), n, residuals, sample_weight, hessian, min_samples_leaf, feature_indices,
        n_features_subset, reg_lambda
    );
}

namespace {

// Column-major node helpers for grow_tree. Column j of a node with n rows is data[j*n, j*n+n).
// Every per-feature sum adds the rows in node order and every per-row dot product adds the
// features in index order, matching the row-major functions above to the bit.

// screen_features on a column-major scaled copy.
void screen_columns(
    double* S,
    int n,
    int p,
    const std::vector<char>& active,
    const double* r,
    const double* w,
    double min_t
) {
    double sw = 0.0;
    double sww = 0.0;
    double swr = 0.0;
    for (int i = 0; i < n; ++i) {
        const double wi = w[i];
        sw += wi;
        sww += wi * wi;
        swr += wi * r[i];
    }
    const double work = static_cast<double>(n) * static_cast<double>(p);
    std::vector<double> mean(static_cast<size_t>(p), 0.0);
    parallel_tasks(p, work, [&](int j) {
        const double* col = S + static_cast<size_t>(j) * static_cast<size_t>(n);
        double m = 0.0;
        for (int i = 0; i < n; ++i) {
            m += w[i] * col[i];
        }
        mean[static_cast<size_t>(j)] = m;
    });
    if (sw <= 0.0) {
        return;
    }
    const double r_mean = swr / sw;
    for (double& m : mean) {
        m /= sw;
    }

    std::vector<double> rc(static_cast<size_t>(n));
    double vr = 0.0;
    for (int i = 0; i < n; ++i) {
        const double wi = w[i];
        const double c = r[i] - r_mean;
        rc[static_cast<size_t>(i)] = c;
        vr += wi * c * c;
    }
    std::vector<double> vx(static_cast<size_t>(p), 0.0);
    std::vector<double> cov(static_cast<size_t>(p), 0.0);
    parallel_tasks(p, work, [&](int j) {
        const double* col = S + static_cast<size_t>(j) * static_cast<size_t>(n);
        const double mj = mean[static_cast<size_t>(j)];
        double v = 0.0;
        double cv = 0.0;
        for (int i = 0; i < n; ++i) {
            const double wi = w[i];
            const double xc = col[i] - mj;
            v += wi * xc * xc;
            cv += wi * rc[static_cast<size_t>(i)] * xc;
        }
        vx[static_cast<size_t>(j)] = v;
        cov[static_cast<size_t>(j)] = cv;
    });

    const double n_eff = sw * sw / std::max(sww, 1e-300);
    const double dof = std::sqrt(std::max(n_eff - 2.0, 1.0));
    std::vector<char> keep(static_cast<size_t>(p), 0);
    bool any_kept = false;
    int best_j = -1;
    double best_t = -1.0;
    for (int j = 0; j < p; ++j) {
        if (!active[static_cast<size_t>(j)]) {
            continue;
        }
        double t = 0.0;
        if (vx[static_cast<size_t>(j)] > 0.0) {
            const double corr = clip(
                cov[static_cast<size_t>(j)] /
                    std::sqrt(std::max(vx[static_cast<size_t>(j)] * vr, 1e-300)),
                -0.999999,
                0.999999
            );
            t = std::abs(corr) * dof / std::sqrt(1.0 - corr * corr);
        }
        if (t > best_t) {
            best_t = t;
            best_j = j;
        }
        if (t >= min_t) {
            keep[static_cast<size_t>(j)] = 1;
            any_kept = true;
        }
    }
    if (best_j < 0) {
        return;
    }
    if (!any_kept) {
        keep[static_cast<size_t>(best_j)] = 1;
    }
    for (int j = 0; j < p; ++j) {
        if (active[static_cast<size_t>(j)] && !keep[static_cast<size_t>(j)]) {
            double* col = S + static_cast<size_t>(j) * static_cast<size_t>(n);
            std::fill(col, col + n, 0.0);
        }
    }
}

// The SEFR coefficients of fit_sefr_linear on a column-major scaled copy (the intercept is not
// needed by grow_tree). Throws, as fit_sefr_linear does, when a class has no weight.
void sefr_columns(
    const double* S,
    int n,
    int p,
    const int* y_bin,
    const double* sample_weight,
    std::vector<double>& coef_out
) {
    coef_out.assign(static_cast<size_t>(p), 0.0);
    double w_pos = 0.0;
    double w_neg = 0.0;
    for (int i = 0; i < n; ++i) {
        if (y_bin[i] == 1) {
            w_pos += sample_weight[i];
        } else {
            w_neg += sample_weight[i];
        }
    }
    if (w_pos <= 0.0 || w_neg <= 0.0) {
        throw std::runtime_error("SEFR requires both classes present");
    }
    const double work = static_cast<double>(n) * static_cast<double>(p);
    parallel_tasks(p, work, [&](int j) {
        const double* col = S + static_cast<size_t>(j) * static_cast<size_t>(n);
        double a_pos = 0.0;
        double a_neg = 0.0;
        for (int i = 0; i < n; ++i) {
            if (y_bin[i] == 1) {
                a_pos += sample_weight[i] * col[i];
            } else {
                a_neg += sample_weight[i] * col[i];
            }
        }
        a_pos /= w_pos;
        a_neg /= w_neg;
        const double denom = a_pos + a_neg + 1e-7;
        coef_out[static_cast<size_t>(j)] = (a_pos - a_neg) / denom;
    });
}

// axis_split_rows on a column-major copy of the node's raw values.
std::tuple<int, double, double> axis_split_columns(
    const double* C,
    int n,
    const double* residuals,
    const double* sample_weight,
    const double* hessian,
    int min_samples_leaf,
    const int* feature_indices,
    int n_features_subset,
    int p,
    double reg_lambda
) {
    const int msl = std::max(1, min_samples_leaf);
    if (n < 2 * msl) {
        return {-1, 0.0, -std::numeric_limits<double>::infinity()};
    }
    const int p_use = feature_indices ? n_features_subset : p;
    double g_total = 0.0;
    double h_total = 0.0;
    for (int i = 0; i < n; ++i) {
        g_total += sample_weight[i] * residuals[i];
        h_total += sample_weight[i] * hessian[i];
    }
    h_total += reg_lambda + kEps;

    std::vector<double> f_gain(static_cast<size_t>(p_use), -std::numeric_limits<double>::infinity());
    std::vector<double> f_thr(static_cast<size_t>(p_use), 0.0);
    const double work = static_cast<double>(n) * static_cast<double>(p_use) * 20.0;
    parallel_tasks(p_use, work, [&](int fj) {
        const int col = feature_indices ? feature_indices[fj] : fj;
        const double* col_v = C + static_cast<size_t>(col) * static_cast<size_t>(n);
        std::vector<int> order;
        stable_order(col_v, n, order);
        std::vector<double> gr(static_cast<size_t>(n));
        std::vector<double> gh(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            const int idx = order[static_cast<size_t>(i)];
            gr[static_cast<size_t>(i)] = sample_weight[idx] * residuals[idx];
            gh[static_cast<size_t>(i)] = sample_weight[idx] * hessian[idx];
        }
        double best_gain = -std::numeric_limits<double>::infinity();
        double best_thr = 0.0;
        double cum_g = 0.0;
        double cum_h = 0.0;
        for (int i = 0; i < n - 1; ++i) {
            cum_g += gr[static_cast<size_t>(i)];
            cum_h += gh[static_cast<size_t>(i)];
            const int n_left = i + 1;
            const int n_right = n - n_left;
            if (n_left < msl || n_right < msl) {
                continue;
            }
            const double va = col_v[order[static_cast<size_t>(i)]];
            const double vb = col_v[order[static_cast<size_t>(i + 1)]];
            if (!(va < vb)) {
                continue;
            }
            const double g_left = cum_g;
            const double h_left = cum_h + reg_lambda + kEps;
            const double g_right = g_total - g_left;
            const double h_right = h_total - cum_h + kEps;
            const double gain =
                (g_left * g_left) / h_left + (g_right * g_right) / h_right -
                (g_total * g_total) / h_total;
            if (std::isfinite(gain) && gain > best_gain) {
                best_gain = gain;
                best_thr = 0.5 * (va + vb);
            }
        }
        f_gain[static_cast<size_t>(fj)] = best_gain;
        f_thr[static_cast<size_t>(fj)] = best_thr;
    });

    int best_j = -1;
    double best_thr = 0.0;
    double best_gain = -std::numeric_limits<double>::infinity();
    for (int fj = 0; fj < p_use; ++fj) {
        if (f_gain[static_cast<size_t>(fj)] > best_gain) {
            best_gain = f_gain[static_cast<size_t>(fj)];
            best_thr = f_thr[static_cast<size_t>(fj)];
            best_j = feature_indices ? feature_indices[fj] : fj;
        }
    }
    if (best_j < 0 || !(best_gain > 0.0)) {
        return {-1, 0.0, best_gain};
    }
    return {best_j, best_thr, best_gain};
}

}  // namespace

Tree grow_tree(
    const double* X,
    int n_samples,
    int n_features,
    const double* residuals,
    const double* p,
    const double* sample_weight,
    const std::vector<int>& idx,
    int depth,
    int max_depth,
    int min_samples_leaf,
    int min_samples_split,
    bool regression,
    SplitMode split_mode,
    double reg_lambda,
    double feature_screening,
    std::mt19937& rng
) {
    Tree tree;
    struct Frame {
        std::vector<int> idx;
        int depth;
        int parent;
        bool is_left;
    };

    tree.nodes.emplace_back();
    tree.root = 0;
    // The scaled copy of a node's rows for the SEFR fit, reused by every node of this tree (a node
    // never has more rows than the root). Each node writes all n x n_features entries it reads.
    std::vector<double> fit_buf;
    std::vector<double> col_buf;
    std::vector<Frame> stack;
    stack.push_back({idx, depth, 0, false});

    while (!stack.empty()) {
        Frame frame = std::move(stack.back());
        stack.pop_back();
        const int node_id = frame.parent;
        const int n = static_cast<int>(frame.idx.size());

        std::vector<double> r_n(static_cast<size_t>(n));
        std::vector<double> p_n(static_cast<size_t>(n));
        std::vector<double> w_n(static_cast<size_t>(n));
        std::vector<double> hess(static_cast<size_t>(n));
        bool all_pos = true;
        bool all_neg = true;
        int pos_count = 0;
        int neg_count = 0;

        for (int i = 0; i < n; ++i) {
            const int row = frame.idx[static_cast<size_t>(i)];
            r_n[static_cast<size_t>(i)] = residuals[row];
            p_n[static_cast<size_t>(i)] = p[row];
            w_n[static_cast<size_t>(i)] = sample_weight[row];
            if (r_n[static_cast<size_t>(i)] > 0.0) {
                all_neg = false;
                ++pos_count;
            }
            if (r_n[static_cast<size_t>(i)] < 0.0) {
                all_pos = false;
                ++neg_count;
            }
            hess[static_cast<size_t>(i)] =
                regression ? 1.0 : std::max(p_n[static_cast<size_t>(i)] * (1.0 - p_n[static_cast<size_t>(i)]), 1e-10);
        }

        auto make_leaf = [&]() {
            tree.nodes[static_cast<size_t>(node_id)].is_leaf = true;
            if (regression) {
                tree.nodes[static_cast<size_t>(node_id)].value =
                    mse_leaf_value(r_n.data(), w_n.data(), n, reg_lambda);
            } else {
                tree.nodes[static_cast<size_t>(node_id)].value =
                    newton_leaf_value(r_n.data(), p_n.data(), w_n.data(), n, reg_lambda);
            }
        };

        if (frame.depth >= max_depth || n < min_samples_split || all_pos || all_neg ||
            pos_count == 0 || neg_count == 0) {
            make_leaf();
            continue;
        }

        std::vector<double> rw(static_cast<size_t>(n));
        double rw_sum = 0.0;
        for (int i = 0; i < n; ++i) {
            rw[static_cast<size_t>(i)] = std::abs(r_n[static_cast<size_t>(i)]) * w_n[static_cast<size_t>(i)];
            rw_sum += rw[static_cast<size_t>(i)];
        }
        if (rw_sum <= 1e-15) {
            make_leaf();
            continue;
        }
        for (int i = 0; i < n; ++i) {
            rw[static_cast<size_t>(i)] /= rw_sum;
        }

        std::vector<int> y_bin(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            y_bin[static_cast<size_t>(i)] = r_n[static_cast<size_t>(i)] > 0.0 ? 1 : 0;
        }

        // The node's rows, column-major (see screen_columns), and their scaled copy for SEFR.
        const size_t need = static_cast<size_t>(n) * static_cast<size_t>(n_features);
        if (col_buf.size() < need) {
            col_buf.resize(need);
        }
        if (fit_buf.size() < need) {
            fit_buf.resize(need);
        }
        double* C = col_buf.data();
        double* S = fit_buf.data();
        const size_t nn = static_cast<size_t>(n);
        const double node_work = static_cast<double>(n) * static_cast<double>(n_features);
        const int chunks = row_chunks(n);
        parallel_tasks(chunks, node_work, [&](int c) {
            const auto [i0, i1] = chunk_range(n, chunks, c);
            for (int i = i0; i < i1; ++i) {
                const int row = frame.idx[static_cast<size_t>(i)];
                const double* xrow = X + static_cast<size_t>(row) * static_cast<size_t>(n_features);
                for (int j = 0; j < n_features; ++j) {
                    C[static_cast<size_t>(j) * nn + static_cast<size_t>(i)] = xrow[j];
                }
            }
        });

        std::vector<double> lo(static_cast<size_t>(n_features), 0.0);
        std::vector<double> hi(static_cast<size_t>(n_features), 0.0);
        std::vector<char> nondegen(static_cast<size_t>(n_features), 0);
        parallel_tasks(n_features, node_work, [&](int j) {
            const double* col = C + static_cast<size_t>(j) * nn;
            double l = std::numeric_limits<double>::infinity();
            double h = -std::numeric_limits<double>::infinity();
            for (int i = 0; i < n; ++i) {
                l = std::min(l, col[i]);
                h = std::max(h, col[i]);
            }
            lo[static_cast<size_t>(j)] = l;
            hi[static_cast<size_t>(j)] = h;
        });
        for (int j = 0; j < n_features; ++j) {
            if (hi[static_cast<size_t>(j)] > lo[static_cast<size_t>(j)]) {
                nondegen[static_cast<size_t>(j)] = 1;
            }
        }

        double oblique_t = kSplitNone;
        double oblique_gain = -std::numeric_limits<double>::infinity();
        std::vector<double> coef(static_cast<size_t>(n_features), 0.0);
        std::vector<double> proj(static_cast<size_t>(n));

        bool any_nondegen = false;
        for (int j = 0; j < n_features; ++j) {
            if (nondegen[static_cast<size_t>(j)]) {
                any_nondegen = true;
                break;
            }
        }

        if (any_nondegen) {
            parallel_tasks(n_features, node_work, [&](int j) {
                const double* col = C + static_cast<size_t>(j) * nn;
                double* out = S + static_cast<size_t>(j) * nn;
                if (nondegen[static_cast<size_t>(j)]) {
                    const double l = lo[static_cast<size_t>(j)];
                    const double span = hi[static_cast<size_t>(j)] - l;
                    for (int i = 0; i < n; ++i) {
                        out[i] = (col[i] - l) / span;
                    }
                } else {
                    std::fill(out, out + n, 0.0);
                }
            });
            if (feature_screening > 0.0) {
                // SEFR weighs every feature on its own, so features unrelated to the residuals
                // still get weights and blur the direction. Keep only those that track them.
                screen_columns(S, n, n_features, nondegen, r_n.data(), w_n.data(), feature_screening);
            }

            std::vector<double> coef_scaled;
            try {
                sefr_columns(S, n, n_features, y_bin.data(), rw.data(), coef_scaled);
                for (int j = 0; j < n_features; ++j) {
                    if (nondegen[static_cast<size_t>(j)]) {
                        const double span = hi[static_cast<size_t>(j)] - lo[static_cast<size_t>(j)];
                        coef[static_cast<size_t>(j)] = coef_scaled[static_cast<size_t>(j)] / span;
                    }
                }
                sanitize_coef(coef);
                // proj[i] = dot_row(row i, coef): features added in index order for every row.
                parallel_tasks(chunks, node_work, [&](int c) {
                    const auto [i0, i1] = chunk_range(n, chunks, c);
                    std::fill(proj.begin() + i0, proj.begin() + i1, 0.0);
                    for (int j = 0; j < n_features; ++j) {
                        const double cj = coef[static_cast<size_t>(j)];
                        const double* col = C + static_cast<size_t>(j) * nn;
                        for (int i = i0; i < i1; ++i) {
                            proj[static_cast<size_t>(i)] += col[i] * cj;
                        }
                    }
                });
                auto split = best_split_threshold(
                    proj.data(),
                    r_n.data(),
                    w_n.data(),
                    hess.data(),
                    n,
                    min_samples_leaf,
                    reg_lambda
                );
                oblique_t = split.first;
                oblique_gain = split.second;
            } catch (...) {
                oblique_t = kSplitNone;
                oblique_gain = -std::numeric_limits<double>::infinity();
            }
        }

        int axis_j = -1;
        double axis_thr = 0.0;
        double axis_gain = -std::numeric_limits<double>::infinity();
        if (split_mode != SplitMode::SefrOnly) {
            bool run_axis = split_mode == SplitMode::Hybrid || split_mode == SplitMode::HybridSampled ||
                            (split_mode == SplitMode::AxisFallback &&
                             (std::isnan(oblique_t) || oblique_gain <= 0.0));
            if (run_axis) {
                std::vector<int> feat_idx;
                const int* feat_ptr = nullptr;
                int feat_n = 0;
                if (split_mode == SplitMode::HybridSampled) {
                    feat_idx = axis_feature_subset(n_features, rng);
                    feat_ptr = feat_idx.data();
                    feat_n = static_cast<int>(feat_idx.size());
                }
                auto axis = axis_split_columns(
                    C,
                    n,
                    r_n.data(),
                    w_n.data(),
                    hess.data(),
                    min_samples_leaf,
                    feat_ptr,
                    feat_n,
                    n_features,
                    reg_lambda
                );
                axis_j = std::get<0>(axis);
                axis_thr = std::get<1>(axis);
                axis_gain = std::get<2>(axis);
            }
        }

        bool use_axis = false;
        if (split_mode == SplitMode::SefrOnly) {
            use_axis = false;
        } else if (split_mode == SplitMode::AxisFallback) {
            use_axis = axis_j >= 0 && std::isnan(oblique_t);
        } else {
            use_axis = axis_j >= 0 && (std::isnan(oblique_t) || axis_gain > oblique_gain);
        }

        double t_star = kSplitNone;
        if (use_axis) {
            std::fill(coef.begin(), coef.end(), 0.0);
            coef[static_cast<size_t>(axis_j)] = 1.0;
            t_star = axis_thr;
            for (int i = 0; i < n; ++i) {
                const int row = frame.idx[static_cast<size_t>(i)];
                proj[static_cast<size_t>(i)] =
                    X[static_cast<size_t>(row) * static_cast<size_t>(n_features) + static_cast<size_t>(axis_j)];
            }
        } else if (!std::isnan(oblique_t)) {
            t_star = oblique_t;
        } else {
            make_leaf();
            continue;
        }

        const double intercept = clip(-t_star, -1e6, 1e6);
        std::vector<int> idx_left;
        std::vector<int> idx_right;
        idx_left.reserve(static_cast<size_t>(n));
        idx_right.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            if (proj[static_cast<size_t>(i)] <= t_star) {
                idx_left.push_back(frame.idx[static_cast<size_t>(i)]);
            } else {
                idx_right.push_back(frame.idx[static_cast<size_t>(i)]);
            }
        }

        if (static_cast<int>(idx_left.size()) < min_samples_leaf ||
            static_cast<int>(idx_right.size()) < min_samples_leaf ||
            idx_left.empty() || idx_right.empty()) {
            make_leaf();
            continue;
        }

        tree.nodes[static_cast<size_t>(node_id)].is_leaf = false;
        tree.nodes[static_cast<size_t>(node_id)].coef = coef;
        tree.nodes[static_cast<size_t>(node_id)].intercept = intercept;

        const int left_id = static_cast<int>(tree.nodes.size());
        tree.nodes.emplace_back();
        tree.nodes[static_cast<size_t>(node_id)].left = left_id;

        const int right_id = static_cast<int>(tree.nodes.size());
        tree.nodes.emplace_back();
        tree.nodes[static_cast<size_t>(node_id)].right = right_id;

        stack.push_back({std::move(idx_right), frame.depth + 1, right_id, false});
        stack.push_back({std::move(idx_left), frame.depth + 1, left_id, true});
    }

    return tree;
}

std::vector<double> predict_tree(
    const Tree& tree,
    const double* X,
    int n_samples,
    int n_features
) {
    std::vector<double> out(static_cast<size_t>(n_samples), 0.0);
    if (tree.root < 0 || tree.nodes.empty()) {
        return out;
    }

    const int chunks = row_chunks(n_samples);
    const double work = static_cast<double>(n_samples) * static_cast<double>(n_features) * 4.0;
    parallel_tasks(chunks, work, [&](int c) {
        const auto [i0, i1] = chunk_range(n_samples, chunks, c);
        for (int i = i0; i < i1; ++i) {
            const double* row = X + static_cast<size_t>(i) * static_cast<size_t>(n_features);
            int node_id = tree.root;
            while (!tree.nodes[static_cast<size_t>(node_id)].is_leaf) {
                const auto& node = tree.nodes[static_cast<size_t>(node_id)];
                const double score = dot_row(row, node.coef, n_features) + node.intercept;
                node_id = score <= 0.0 ? node.left : node.right;
            }
            out[static_cast<size_t>(i)] = tree.nodes[static_cast<size_t>(node_id)].value;
        }
    });
    return out;
}

ClassifierModel fit_classifier(
    const double* X,
    int n_samples,
    int n_features,
    const int64_t* y_idx,
    const double* sample_weight,
    int n_classes,
    int n_estimators,
    double learning_rate,
    int max_depth,
    int min_samples_leaf,
    int min_samples_split,
    double subsample,
    SplitMode split_mode,
    double reg_lambda,
    double feature_screening,
    uint32_t random_state,
    const ValidationSet& validation,
    const TimeBudget& time_budget
) {
    check_validation_classes(validation, n_classes);
    const bool validating = has_validation(validation);
    EarlyStopper stopper(validation.early_stopping_rounds, time_budget.seconds);

    ClassifierModel model;
    model.n_features = n_features;
    model.n_classes = n_classes;
    model.learning_rate = learning_rate;
    model.multiclass = n_classes > 2;
    model.trees_per_stage = model.multiclass ? n_classes : 1;

    std::mt19937 rng(random_state);

    if (!model.multiclass) {
        double w_sum = 0.0;
        double pos_sum = 0.0;
        for (int i = 0; i < n_samples; ++i) {
            w_sum += sample_weight[i];
            pos_sum += sample_weight[i] * static_cast<double>(y_idx[i]);
        }
        w_sum += 1e-15;
        const double pos_rate = clip(pos_sum / w_sum, 1e-10, 1.0 - 1e-10);
        model.init_score = {std::log(pos_rate / (1.0 - pos_rate))};

        std::vector<double> F(static_cast<size_t>(n_samples), model.init_score[0]);
        std::vector<double> F_val(
            static_cast<size_t>(validating ? validation.n_samples : 0), model.init_score[0]
        );
        model.trees_flat.reserve(static_cast<size_t>(n_estimators));

        for (int stage = 0; stage < n_estimators; ++stage) {
            std::vector<double> p(static_cast<size_t>(n_samples));
            std::vector<double> residuals(static_cast<size_t>(n_samples));
            for (int i = 0; i < n_samples; ++i) {
                p[static_cast<size_t>(i)] = 1.0 / (1.0 + std::exp(-F[static_cast<size_t>(i)]));
                p[static_cast<size_t>(i)] = clip(p[static_cast<size_t>(i)], 1e-10, 1.0 - 1e-10);
                residuals[static_cast<size_t>(i)] =
                    static_cast<double>(y_idx[i]) - p[static_cast<size_t>(i)];
            }

            std::vector<int> fit_idx;
            const double* X_fit = X;
            const double* r_fit = residuals.data();
            const double* p_fit = p.data();
            const double* w_fit = sample_weight;
            int n_fit = n_samples;

            std::vector<double> r_buf;
            std::vector<double> p_buf;
            std::vector<double> w_buf;
            if (subsample < 1.0) {
                const int n_sub = std::max(1, static_cast<int>(subsample * n_samples));
                fit_idx.resize(static_cast<size_t>(n_sub));
                std::vector<int> all(static_cast<size_t>(n_samples));
                std::iota(all.begin(), all.end(), 0);
                std::shuffle(all.begin(), all.end(), rng);
                for (int i = 0; i < n_sub; ++i) {
                    fit_idx[static_cast<size_t>(i)] = all[static_cast<size_t>(i)];
                }
                n_fit = n_sub;
                r_buf.resize(static_cast<size_t>(n_sub));
                p_buf.resize(static_cast<size_t>(n_sub));
                w_buf.resize(static_cast<size_t>(n_sub));
                for (int i = 0; i < n_sub; ++i) {
                    const int idx = fit_idx[static_cast<size_t>(i)];
                    r_buf[static_cast<size_t>(i)] = residuals[static_cast<size_t>(idx)];
                    p_buf[static_cast<size_t>(i)] = p[static_cast<size_t>(idx)];
                    w_buf[static_cast<size_t>(i)] = sample_weight[idx];
                }
                r_fit = r_buf.data();
                p_fit = p_buf.data();
                w_fit = w_buf.data();
            } else {
                fit_idx.resize(static_cast<size_t>(n_samples));
                std::iota(fit_idx.begin(), fit_idx.end(), 0);
            }

            Tree tree = grow_tree(
                X,
                n_samples,
                n_features,
                residuals.data(),
                p.data(),
                sample_weight,
                fit_idx,
                0,
                max_depth,
                min_samples_leaf,
                min_samples_split,
                false,
                split_mode,
                reg_lambda,
                feature_screening,
                rng
            );
            model.trees_flat.push_back(std::move(tree));

            const std::vector<double> pred =
                predict_tree(model.trees_flat.back(), X, n_samples, n_features);
            for (int i = 0; i < n_samples; ++i) {
                F[static_cast<size_t>(i)] += learning_rate * pred[static_cast<size_t>(i)];
            }

            if (validating) {
                add_tree_scores(model.trees_flat.back(), validation, n_features, learning_rate, F_val);
                if (stopper.update(binary_log_loss(F_val, validation.y_idx), stage + 1)) {
                    break;
                }
            }
            if (!validating && stopper.out_of_time()) {
                break;
            }
        }
        model.best_iteration = stopper.finish(model.trees_flat, 1, model.validation_loss);
        return model;
    }

    model.mc_leaf_scale = static_cast<double>(n_classes - 1) / static_cast<double>(n_classes);
    model.init_score.assign(static_cast<size_t>(n_classes), 0.0);
    double w_sum = 0.0;
    std::vector<double> class_w(static_cast<size_t>(n_classes), 0.0);
    for (int i = 0; i < n_samples; ++i) {
        w_sum += sample_weight[i];
        class_w[static_cast<size_t>(y_idx[i])] += sample_weight[i];
    }
    w_sum += 1e-15;
    for (int k = 0; k < n_classes; ++k) {
        const double prior = clip(class_w[static_cast<size_t>(k)] / w_sum, 1e-10, 1.0 - 1e-10);
        model.init_score[static_cast<size_t>(k)] = std::log(prior);
    }

    std::vector<std::vector<double>> F(
        static_cast<size_t>(n_samples),
        std::vector<double>(static_cast<size_t>(n_classes))
    );
    for (int i = 0; i < n_samples; ++i) {
        F[static_cast<size_t>(i)] = model.init_score;
    }

    // Row-major (n_val, K) validation scores.
    std::vector<double> F_val;
    if (validating) {
        F_val.resize(static_cast<size_t>(validation.n_samples) * static_cast<size_t>(n_classes));
        for (int i = 0; i < validation.n_samples; ++i) {
            std::copy(
                model.init_score.begin(),
                model.init_score.end(),
                F_val.begin() + static_cast<std::ptrdiff_t>(i) * n_classes
            );
        }
    }

    model.trees_flat.reserve(static_cast<size_t>(n_estimators * n_classes));

    for (int stage = 0; stage < n_estimators; ++stage) {
        std::vector<std::vector<double>> P(
            static_cast<size_t>(n_samples),
            std::vector<double>(static_cast<size_t>(n_classes))
        );
        for (int i = 0; i < n_samples; ++i) {
            double fmax = F[static_cast<size_t>(i)][0];
            for (int k = 1; k < n_classes; ++k) {
                fmax = std::max(fmax, F[static_cast<size_t>(i)][static_cast<size_t>(k)]);
            }
            double denom = 0.0;
            for (int k = 0; k < n_classes; ++k) {
                P[static_cast<size_t>(i)][static_cast<size_t>(k)] =
                    std::exp(F[static_cast<size_t>(i)][static_cast<size_t>(k)] - fmax);
                denom += P[static_cast<size_t>(i)][static_cast<size_t>(k)];
            }
            for (int k = 0; k < n_classes; ++k) {
                P[static_cast<size_t>(i)][static_cast<size_t>(k)] /= denom;
                P[static_cast<size_t>(i)][static_cast<size_t>(k)] =
                    clip(P[static_cast<size_t>(i)][static_cast<size_t>(k)], 1e-10, 1.0 - 1e-10);
            }
        }

        std::vector<int> fit_idx;
        if (subsample < 1.0) {
            const int n_sub = std::max(1, static_cast<int>(subsample * n_samples));
            fit_idx.resize(static_cast<size_t>(n_sub));
            std::vector<int> all(static_cast<size_t>(n_samples));
            std::iota(all.begin(), all.end(), 0);
            std::shuffle(all.begin(), all.end(), rng);
            for (int i = 0; i < n_sub; ++i) {
                fit_idx[static_cast<size_t>(i)] = all[static_cast<size_t>(i)];
            }
        } else {
            fit_idx.resize(static_cast<size_t>(n_samples));
            std::iota(fit_idx.begin(), fit_idx.end(), 0);
        }

        for (int k = 0; k < n_classes; ++k) {
            std::vector<double> residuals(static_cast<size_t>(n_samples));
            std::vector<double> p_k(static_cast<size_t>(n_samples));
            for (int i = 0; i < n_samples; ++i) {
                const double yk = y_idx[i] == k ? 1.0 : 0.0;
                residuals[static_cast<size_t>(i)] = yk - P[static_cast<size_t>(i)][static_cast<size_t>(k)];
                p_k[static_cast<size_t>(i)] = P[static_cast<size_t>(i)][static_cast<size_t>(k)];
            }

            Tree tree = grow_tree(
                X,
                n_samples,
                n_features,
                residuals.data(),
                p_k.data(),
                sample_weight,
                fit_idx,
                0,
                max_depth,
                min_samples_leaf,
                min_samples_split,
                false,
                split_mode,
                reg_lambda,
                feature_screening,
                rng
            );
            model.trees_flat.push_back(std::move(tree));

            const std::vector<double> pred =
                predict_tree(model.trees_flat.back(), X, n_samples, n_features);
            for (int i = 0; i < n_samples; ++i) {
                F[static_cast<size_t>(i)][static_cast<size_t>(k)] +=
                    learning_rate * model.mc_leaf_scale * pred[static_cast<size_t>(i)];
            }

            if (validating) {
                const std::vector<double> pred_val = predict_tree(
                    model.trees_flat.back(), validation.X, validation.n_samples, n_features
                );
                for (int i = 0; i < validation.n_samples; ++i) {
                    F_val[static_cast<size_t>(i) * static_cast<size_t>(n_classes) + static_cast<size_t>(k)] +=
                        learning_rate * model.mc_leaf_scale * pred_val[static_cast<size_t>(i)];
                }
            }
        }

        if (validating &&
            stopper.update(multiclass_log_loss(F_val, n_classes, validation.y_idx), stage + 1)) {
            break;
        }
        if (!validating && stopper.out_of_time()) {
            break;
        }
    }

    model.best_iteration = stopper.finish(model.trees_flat, n_classes, model.validation_loss);
    return model;
}

RegressorModel fit_regressor(
    const double* X,
    int n_samples,
    int n_features,
    const double* y,
    const double* sample_weight,
    int n_estimators,
    double learning_rate,
    int max_depth,
    int min_samples_leaf,
    int min_samples_split,
    double subsample,
    SplitMode split_mode,
    double reg_lambda,
    double feature_screening,
    uint32_t random_state,
    const ValidationSet& validation,
    const TimeBudget& time_budget
) {
    const bool validating = has_validation(validation);
    EarlyStopper stopper(validation.early_stopping_rounds, time_budget.seconds);

    RegressorModel model;
    model.n_features = n_features;
    model.learning_rate = learning_rate;

    double w_sum = 0.0;
    double y_sum = 0.0;
    for (int i = 0; i < n_samples; ++i) {
        w_sum += sample_weight[i];
        y_sum += sample_weight[i] * y[i];
    }
    model.init_score = y_sum / (w_sum + 1e-15);

    std::vector<double> F(static_cast<size_t>(n_samples), model.init_score);
    std::vector<double> F_val(
        static_cast<size_t>(validating ? validation.n_samples : 0), model.init_score
    );
    model.trees.reserve(static_cast<size_t>(n_estimators));
    std::mt19937 rng(random_state);

    for (int stage = 0; stage < n_estimators; ++stage) {
        std::vector<double> residuals(static_cast<size_t>(n_samples));
        for (int i = 0; i < n_samples; ++i) {
            residuals[static_cast<size_t>(i)] = y[i] - F[static_cast<size_t>(i)];
        }

        std::vector<int> fit_idx;
        if (subsample < 1.0) {
            const int n_sub = std::max(1, static_cast<int>(subsample * n_samples));
            fit_idx.resize(static_cast<size_t>(n_sub));
            std::vector<int> all(static_cast<size_t>(n_samples));
            std::iota(all.begin(), all.end(), 0);
            std::shuffle(all.begin(), all.end(), rng);
            for (int i = 0; i < n_sub; ++i) {
                fit_idx[static_cast<size_t>(i)] = all[static_cast<size_t>(i)];
            }
        } else {
            fit_idx.resize(static_cast<size_t>(n_samples));
            std::iota(fit_idx.begin(), fit_idx.end(), 0);
        }

        std::vector<double> p_dummy(static_cast<size_t>(n_samples), 1.0);
        Tree tree = grow_tree(
            X,
            n_samples,
            n_features,
            residuals.data(),
            p_dummy.data(),
            sample_weight,
            fit_idx,
            0,
            max_depth,
            min_samples_leaf,
            min_samples_split,
            true,
            split_mode,
            reg_lambda,
            feature_screening,
            rng
        );
        model.trees.push_back(std::move(tree));

        const std::vector<double> pred =
            predict_tree(model.trees.back(), X, n_samples, n_features);
        for (int i = 0; i < n_samples; ++i) {
            F[static_cast<size_t>(i)] += learning_rate * pred[static_cast<size_t>(i)];
        }

        if (validating) {
            add_tree_scores(model.trees.back(), validation, n_features, learning_rate, F_val);
            if (stopper.update(squared_error(F_val, validation.y), stage + 1)) {
                break;
            }
        }
        if (!validating && stopper.out_of_time()) {
            break;
        }
    }

    model.best_iteration = stopper.finish(model.trees, 1, model.validation_loss);
    return model;
}

std::vector<double> predict_classifier_decision_binary(
    const ClassifierModel& model,
    const double* X,
    int n_samples
) {
    std::vector<double> F(static_cast<size_t>(n_samples), model.init_score[0]);
    for (const Tree& tree : model.trees_flat) {
        const std::vector<double> pred = predict_tree(tree, X, n_samples, model.n_features);
        for (int i = 0; i < n_samples; ++i) {
            F[static_cast<size_t>(i)] += model.learning_rate * pred[static_cast<size_t>(i)];
        }
    }
    return F;
}

std::vector<std::vector<double>> predict_classifier_decision_multiclass(
    const ClassifierModel& model,
    const double* X,
    int n_samples
) {
    std::vector<std::vector<double>> F(
        static_cast<size_t>(n_samples),
        model.init_score
    );
    const int K = model.n_classes;
    for (size_t stage = 0; stage < model.trees_flat.size() / static_cast<size_t>(K); ++stage) {
        for (int k = 0; k < K; ++k) {
            const Tree& tree = model.trees_flat[stage * static_cast<size_t>(K) + static_cast<size_t>(k)];
            const std::vector<double> pred = predict_tree(tree, X, n_samples, model.n_features);
            for (int i = 0; i < n_samples; ++i) {
                F[static_cast<size_t>(i)][static_cast<size_t>(k)] +=
                    model.learning_rate * model.mc_leaf_scale * pred[static_cast<size_t>(i)];
            }
        }
    }
    return F;
}

std::vector<double> predict_classifier_proba_pos(
    const ClassifierModel& model,
    const double* X,
    int n_samples
) {
    const std::vector<double> df = predict_classifier_decision_binary(model, X, n_samples);
    std::vector<double> proba(static_cast<size_t>(n_samples));
    for (int i = 0; i < n_samples; ++i) {
        double p = 1.0 / (1.0 + std::exp(-df[static_cast<size_t>(i)]));
        proba[static_cast<size_t>(i)] = clip(p, 1e-10, 1.0 - 1e-10);
    }
    return proba;
}

std::vector<std::vector<double>> predict_classifier_proba_multiclass(
    const ClassifierModel& model,
    const double* X,
    int n_samples
) {
    const auto F = predict_classifier_decision_multiclass(model, X, n_samples);
    std::vector<std::vector<double>> proba(
        static_cast<size_t>(n_samples),
        std::vector<double>(static_cast<size_t>(model.n_classes))
    );
    for (int i = 0; i < n_samples; ++i) {
        double fmax = F[static_cast<size_t>(i)][0];
        for (int k = 1; k < model.n_classes; ++k) {
            fmax = std::max(fmax, F[static_cast<size_t>(i)][static_cast<size_t>(k)]);
        }
        double denom = 0.0;
        for (int k = 0; k < model.n_classes; ++k) {
            proba[static_cast<size_t>(i)][static_cast<size_t>(k)] =
                std::exp(F[static_cast<size_t>(i)][static_cast<size_t>(k)] - fmax);
            denom += proba[static_cast<size_t>(i)][static_cast<size_t>(k)];
        }
        double renorm = 0.0;
        for (int k = 0; k < model.n_classes; ++k) {
            proba[static_cast<size_t>(i)][static_cast<size_t>(k)] =
                clip(proba[static_cast<size_t>(i)][static_cast<size_t>(k)] / denom, 1e-10, 1.0 - 1e-10);
            renorm += proba[static_cast<size_t>(i)][static_cast<size_t>(k)];
        }
        for (int k = 0; k < model.n_classes; ++k) {
            proba[static_cast<size_t>(i)][static_cast<size_t>(k)] /= renorm;
        }
    }
    return proba;
}

std::vector<double> predict_regressor(
    const RegressorModel& model,
    const double* X,
    int n_samples
) {
    std::vector<double> out(static_cast<size_t>(n_samples), model.init_score);
    for (const Tree& tree : model.trees) {
        const std::vector<double> pred = predict_tree(tree, X, n_samples, model.n_features);
        for (int i = 0; i < n_samples; ++i) {
            out[static_cast<size_t>(i)] += model.learning_rate * pred[static_cast<size_t>(i)];
        }
    }
    return out;
}

std::size_t tree_size_bytes(const Tree& tree) {
    std::size_t bytes = sizeof(Tree);
    bytes += tree.nodes.size() * sizeof(TreeNode);
    for (const TreeNode& node : tree.nodes) {
        bytes += node.coef.size() * sizeof(double);
    }
    return bytes;
}

std::size_t classifier_model_size_bytes(const ClassifierModel& model) {
    std::size_t bytes = sizeof(ClassifierModel);
    bytes += model.init_score.size() * sizeof(double);
    bytes += model.classes.size() * sizeof(int64_t);
    for (const Tree& tree : model.trees_flat) {
        bytes += tree_size_bytes(tree);
    }
    return bytes;
}

std::size_t regressor_model_size_bytes(const RegressorModel& model) {
    std::size_t bytes = sizeof(RegressorModel);
    for (const Tree& tree : model.trees) {
        bytes += tree_size_bytes(tree);
    }
    return bytes;
}

ThreadLimit::ThreadLimit(int n_threads) : previous_(thread_limit()) {
    thread_limit() = std::max(0, n_threads);
}

ThreadLimit::~ThreadLimit() { thread_limit() = previous_; }

}  // namespace sefrboost
