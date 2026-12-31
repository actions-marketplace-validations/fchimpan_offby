package linter

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/fchimpan/offby/internal/process"
)

// Result captures the outcome of verifying one check point.
type Result struct {
	Point    CheckPoint
	Passed   bool
	Cached   bool
	Duration time.Duration
	Output   string
	TimedOut bool
	Canceled bool
	Err      error
	Reason   GapReason // why the check failed (empty when passed, timed out, canceled, or errored)
	Hint     string    // actionable diagnostic explaining how to close the gap
	Boundary *Boundary // baseline coverage of the equality boundary, when available
	Flips    []Flip    // runtime flip sites captured when a weak-assertion gap occurred
}

// Summary aggregates all check verification results.
type Summary struct {
	Total    int
	Passed   int
	TimedOut int
	Gaps     int
	Errors   int
	Canceled int
	Cached   int
	Duration time.Duration
	Results  []Result
}

// RunnerConfig controls test binary execution behavior.
type RunnerConfig struct {
	Workers             int
	Timeout             time.Duration
	AutoTimeout         bool   // scale per-package timeout from VerifyBaseline duration, capped by Timeout
	Count               int    // -test.count value forwarded to test binaries (defaults to 1 when <= 0)
	Run                 string // -run regex passed to go test
	Short               bool   // pass -test.short to test binaries
	SkipRouteCollection bool   // skip collecting per-check baseline test routes (e.g., -cover mode)
	CollectTestLog      bool   // pass -test.testlogfile to collect runtime env/file inputs for test caching
}

// ProgressFunc is called after each check completes. It may be nil.
type ProgressFunc func(result Result, done, total int)

// OperandPair holds formatted operand values observed in a baseline run.
type OperandPair struct {
	LHS string `json:"lhs"`
	RHS string `json:"rhs"`
}

// Boundary describes baseline coverage of an ordered comparison's equality boundary.
type Boundary struct {
	Status  string       `json:"status"`
	Hint    string       `json:"hint,omitempty"`
	LHS     string       `json:"lhs,omitempty"`
	RHS     string       `json:"rhs,omitempty"`
	Less    *OperandPair `json:"less,omitempty"`
	Greater *OperandPair `json:"greater,omitempty"`
	Tests   []TestSite   `json:"tests,omitempty"`
}

// BoundaryFor returns boundary coverage when baseline telemetry supports it.
func BoundaryFor(pkg *InstrumentedPackage, pt CheckPoint) *Boundary {
	if pkg == nil || !isOrderedToken(pt.Original) {
		return nil
	}
	b := &Boundary{LHS: pt.LHSExpr, RHS: pt.RHSExpr}
	if pkg.NoTests {
		b.Status = "no_tests"
		return b
	}
	if pkg.Reached == nil {
		return nil
	}
	if !pkg.Reached[pt.CheckID] {
		b.Status = "uncovered"
		return b
	}
	hit, ok := pkg.Baseline[pt.CheckID]
	if !ok || !hit.Reached {
		return nil
	}
	if hit.BoundaryHit {
		b.Status = "covered"
		return b
	}
	if hit.SawLT && hit.LTA != "" && hit.LTB != "" {
		b.Less = &OperandPair{LHS: hit.LTA, RHS: hit.LTB}
	}
	if hit.SawGT && hit.GTA != "" && hit.GTB != "" {
		b.Greater = &OperandPair{LHS: hit.GTA, RHS: hit.GTB}
	}
	b.Tests = slices.Clone(hit.Sites)
	b.Status = string(ReasonBoundaryMiss)
	b.Hint = formatBoundaryMissHint(pt, hit)
	return b
}

// CoverageResult holds baseline boundary coverage for one ordered comparison.
type CoverageResult struct {
	Point    CheckPoint
	Boundary *Boundary
}

// CoverageSummary aggregates boundary coverage across selected packages.
type CoverageSummary struct {
	Total   int
	Covered int
	Results []CoverageResult
}

// CollectCoverage derives boundary coverage from the baseline without running checks.
func CollectCoverage(pkgs map[string]*InstrumentedPackage) (*CoverageSummary, error) {
	s := &CoverageSummary{Results: []CoverageResult{}}
	for _, pkg := range pkgs {
		for _, pt := range pkg.Checks {
			b := BoundaryFor(pkg, pt)
			if b == nil {
				return nil, fmt.Errorf("invalid boundary telemetry for %s:%d:%d", pt.File, pt.Line, pt.Column)
			}
			s.Results = append(s.Results, CoverageResult{Point: pt, Boundary: b})
			if b.Status == "covered" {
				s.Covered++
			}
		}
	}
	slices.SortFunc(s.Results, func(x, y CoverageResult) int {
		a, b := x.Point, y.Point
		return cmp.Or(cmp.Compare(a.File, b.File), cmp.Compare(a.Line, b.Line),
			cmp.Compare(a.Column, b.Column), cmp.Compare(a.ImportPath, b.ImportPath))
	})
	s.Total = len(s.Results)
	return s, nil
}

// RunInstrumented verifies all checks using pre-built test binaries.
func RunInstrumented(ctx context.Context, pkgs map[string]*InstrumentedPackage, cfg RunnerConfig, progress ProgressFunc) *Summary {
	type job struct {
		pkg    *InstrumentedPackage
		offset int
	}
	var keys []string
	for key := range pkgs {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	var jobs []job
	total := 0
	for _, key := range keys {
		p := pkgs[key]
		jobs = append(jobs, job{pkg: p, offset: total})
		total += len(p.Checks)
	}
	start := time.Now()
	results := make([]Result, total)
	reported := make([]bool, total)
	for ji := range jobs {
		j := &jobs[ji]
		for i, pt := range j.pkg.Checks {
			results[j.offset+i] = Result{Point: pt, Canceled: true, Boundary: BoundaryFor(j.pkg, pt)}
		}
	}
	type checkTask struct {
		pkg *InstrumentedPackage
		idx int
	}

	var mu sync.Mutex
	done := 0
	report := func(idx int, r Result) {
		mu.Lock()
		defer mu.Unlock()
		reported[idx] = true
		done++
		if progress != nil {
			progress(r, done, total)
		}
	}

	var tasks []checkTask
	if ctx.Err() == nil { //offby:skip
		for _, j := range jobs {
			for i := range j.pkg.Checks {
				if ctx.Err() != nil {
					break
				}
				idx := j.offset + i
				if isZeroExecCheck(j.pkg, results[idx]) {
					r := runSingleCheck(ctx, j.pkg, results[idx], cfg)
					if !r.Passed && !r.TimedOut {
						j.pkg.hasGap.Store(true)
					}
					results[idx] = r
					report(idx, r)
					continue
				}
				tasks = append(tasks, checkTask{pkg: j.pkg, idx: idx})
			}
		}
	}

	// Schedule checks from slower baseline packages first (Longest Processing Time)
	// across the global worker pool so single-package and skewed multi-package
	// repositories utilize all workers while minimizing tail stragglers.
	slices.SortFunc(tasks, func(a, b checkTask) int {
		return cmp.Or(
			cmp.Compare(b.pkg.BaselineDuration, a.pkg.BaselineDuration),
			cmp.Compare(a.pkg.ImportPath, b.pkg.ImportPath),
			cmp.Compare(a.idx, b.idx),
		)
	})

	numWorkers := min(len(tasks), max(1, cfg.Workers))
	var nextTask atomic.Int64
	var wg sync.WaitGroup
	for range numWorkers {
		if ctx.Err() != nil {
			break
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				if ctx.Err() != nil {
					return
				}
				ti := int(nextTask.Add(1) - 1)
				if ti >= len(tasks) { //offby:skip
					return
				}
				t := tasks[ti]
				r := runSingleCheck(ctx, t.pkg, results[t.idx], cfg)
				if !r.Passed && !r.TimedOut { //offby:skip -- I/O fast-path: packages with gaps/errors/cancels are never saved to cache
					t.pkg.hasGap.Store(true)
				}
				results[t.idx] = r
				report(t.idx, r)
			}
		}()
	}
	wg.Wait()
	for i, r := range results {
		if !reported[i] {
			report(i, r)
		}
	}

	summary := &Summary{
		Total:    total,
		Duration: time.Since(start),
		Results:  results,
	}
	for _, r := range results {
		switch {
		case r.Canceled:
			summary.Canceled++
		case r.Err != nil:
			summary.Errors++
		case r.TimedOut:
			summary.TimedOut++
		case r.Passed:
			summary.Passed++
		default:
			summary.Gaps++
		}
	}
	return summary
}

//offby:skip
func isZeroExecCheck(pkg *InstrumentedPackage, r Result) bool {
	if pkg.NoTests {
		return true
	}
	if pkg.Reached != nil && !pkg.Reached[r.Point.CheckID] {
		return true
	}
	if r.Boundary != nil && r.Boundary.Status == string(ReasonBoundaryMiss) {
		return true
	}
	return false
}

const (
	testTimeoutBackstop   = 5 * time.Second
	minAutoTimeout        = 2 * time.Second
	autoTimeoutMultiplier = 5
	autoTimeoutPadding    = time.Second
)

func effectiveTimeout(pkg *InstrumentedPackage, cfg RunnerConfig) time.Duration {
	if !cfg.AutoTimeout || pkg.BaselineDuration <= 0 {
		return cfg.Timeout
	}
	scaled := max(minAutoTimeout, time.Duration(autoTimeoutMultiplier)*pkg.BaselineDuration+autoTimeoutPadding)
	return min(scaled, cfg.Timeout)
}

func testArgs(cfg RunnerConfig) []string {
	return testArgsWithOptions(cfg.Timeout, cfg.Count, cfg.Run, cfg.Short, "")
}

func testArgsWithTimeout(timeout time.Duration, run string, short bool) []string {
	return testArgsWithOptions(timeout, 1, run, short, "")
}

func testArgsWithOptions(timeout time.Duration, count int, run string, short bool, testlogPath string) []string {
	args := []string{
		"-test.failfast",
		fmt.Sprintf("-test.count=%d", max(1, count)),
		fmt.Sprintf("-test.timeout=%s", timeout+testTimeoutBackstop),
	}
	if short {
		args = append(args, "-test.short")
	}
	if run != "" {
		args = append(args, "-test.run", run)
	}
	if testlogPath != "" {
		args = append(args, "-test.testlogfile="+testlogPath)
	}
	return args
}

func parseHitBitmap(data []byte) map[int]bool {
	reached, _ := ParseBaselineHits(data)
	return reached
}

// VerifyBaseline runs each package's test binary once unmodified and returns an
// error if any package's tests fail.
func VerifyBaseline(ctx context.Context, pkgs map[string]*InstrumentedPackage, cfg RunnerConfig) error {
	sem := make(chan struct{}, max(1, cfg.Workers))
	var mu sync.Mutex
	var firstErr error
	var wg sync.WaitGroup

launch:
	for _, pkg := range pkgs {
		if pkg.NoTests {
			continue
		}
		select {
		case sem <- struct{}{}:
		case <-ctx.Done():
			break launch
		}
		wg.Add(1)
		go func(p *InstrumentedPackage) {
			defer wg.Done()
			defer func() { <-sem }()

			var hitPath, testsPath, sitesPath, testlogPath string
			if p.TempDir != "" {
				hitPath = filepath.Join(p.TempDir, "baseline.hits")
				sitesPath = filepath.Join(p.TempDir, "baseline.sites")
				_ = os.Remove(sitesPath)
				if cfg.Run == "" && !cfg.SkipRouteCollection {
					testsPath = filepath.Join(p.TempDir, "baseline.tests")
					_ = os.Remove(testsPath)
				}
				if cfg.CollectTestLog {
					testlogPath = p.nextTestLogPath("baseline")
					_ = os.Remove(testlogPath)
				}
			}

			baseStart := time.Now()
			testCtx, cancel := context.WithTimeout(ctx, cfg.Timeout)
			defer cancel()

			args := testArgsWithOptions(cfg.Timeout, cfg.Count, cfg.Run, cfg.Short, testlogPath)
			cmd := process.Command(testCtx, p.BinaryPath, args...)
			cmd.Dir = p.Dir
			cmd.Env = append(os.Environ(),
				"OFFBY_ID=0",
				"OFFBY_PKG="+p.ImportPath,
				"OFFBY_HIT_FILE="+hitPath,
				"OFFBY_HIT_PKG="+p.ImportPath,
				"OFFBY_TESTS_FILE="+testsPath,
				"OFFBY_SITES_FILE="+sitesPath,
				"OFFBY_LOOP_BOUND=0",
				"OFFBY_PKG_LOOP_BOUND=0",
				"OFFBY_LOOP_FILE=",
				"OFFBY_FLIP_FILE=",
			)
			output, err := process.CombinedOutput(cmd, 64<<10)
			if err != nil {
				if testlogPath != "" {
					_ = os.Remove(testlogPath)
				}
				mu.Lock()
				if firstErr == nil {
					firstErr = fmt.Errorf("package %s: baseline tests failed: %w\n%s", p.ImportPath, err, trimBaselineOutput(output))
				}
				mu.Unlock()
				return
			}
			p.BaselineDuration = time.Since(baseStart)
			if hitPath != "" {
				if hitData, rerr := os.ReadFile(hitPath); rerr == nil {
					p.Reached, p.Baseline = ParseBaselineHits(hitData)
					p.PkgLoopBound = packageCallBound(p.Baseline)
				}
				_ = os.Remove(hitPath)
			}
			if sitesPath != "" {
				if sitesData, rerr := os.ReadFile(sitesPath); rerr == nil && p.Baseline != nil {
					for id, sites := range ParseBaselineSites(sitesData) {
						if h, ok := p.Baseline[id]; ok {
							h.Sites = sites
							p.Baseline[id] = h
						}
					}
				}
				_ = os.Remove(sitesPath)
			}
			if testsPath != "" {
				if routeData, rerr := os.ReadFile(testsPath); rerr == nil {
					p.CheckRoutes = ParseBaselineTestRoutes(routeData)
				}
				_ = os.Remove(testsPath)
			}
			if testlogPath != "" {
				if logData, rerr := os.ReadFile(testlogPath); rerr == nil {
					p.recordBaselineTestLog(logData)
				}
				_ = os.Remove(testlogPath)
			}
		}(pkg)
	}
	wg.Wait()
	if firstErr != nil {
		return firstErr
	}
	return ctx.Err()
}

func trimBaselineOutput(out []byte) string {
	const maxLen = 2000
	s := strings.TrimRight(string(out), "\n")
	if len(s) > maxLen {
		s = "...(truncated)...\n" + s[len(s)-maxLen:]
	}
	return s
}

func (p *InstrumentedPackage) routedRunFor(checkID int, userRun string) string {
	if userRun != "" || p.CheckRoutes == nil || p.TempDir == "" {
		return ""
	}
	route, ok := p.CheckRoutes[checkID]
	if !ok {
		return ""
	}
	regex := RouteRegex(route, p.ValidTests)
	if regex == "" || p.isRouteBroken(regex) {
		return ""
	}
	return regex
}

func (p *InstrumentedPackage) runGuarded(exclusive bool, fn func() (Result, bool)) (Result, bool, bool) {
	if exclusive || p.serialOnly.Load() {
		p.execMu.Lock()
		defer p.execMu.Unlock()
		res, flipped := fn()
		return res, flipped, false
	}
	p.execMu.RLock()
	in := p.inFlight.Add(1)
	s0 := p.startSeq.Add(1)
	res, flipped := fn()
	rem := p.inFlight.Add(-1)
	s1 := p.startSeq.Load()
	p.execMu.RUnlock()
	overlapped := in > 1 || rem > 0 || s1 != s0 //offby:skip
	return res, flipped, overlapped
}

// looksLikeContentionError reports whether test failure output exhibits OS/DB/port
// resource-contention signatures that can arise when two test processes of the same
// package execute concurrently in the same directory.
func looksLikeContentionError(out string) bool {
	lower := strings.ToLower(out)
	for _, sig := range []string{
		"file exists",
		"address already in use",
		"database is locked",
		"resource temporarily unavailable",
		"text file busy",
		"sharing violation",
		".lock",
	} {
		if strings.Contains(lower, sig) {
			return true
		}
	}
	return false
}

func isExecutableKill(res Result) bool {
	return !res.Canceled && res.Err == nil && !res.TimedOut && res.Passed
}

func isCleanSurvival(res Result) bool {
	return !res.Canceled && res.Err == nil && !res.TimedOut && !res.Passed
}

func execFullSuiteVerified(ctx context.Context, pkg *InstrumentedPackage, r Result, cfg RunnerConfig) Result {
	res, flipped, overlapped := pkg.runGuarded(false, func() (Result, bool) {
		return execCheckProcess(ctx, pkg, r, cfg, cfg.Run)
	})
	if !overlapped || !isExecutableKill(res) {
		return res
	}
	unflippedKill := !flipped && pkg.Baseline != nil && pkg.TempDir != ""
	if !unflippedKill && !looksLikeContentionError(res.Output) {
		return res
	}
	retryRes, _, _ := pkg.runGuarded(true, func() (Result, bool) {
		return execCheckProcess(ctx, pkg, r, cfg, cfg.Run)
	})
	if isCleanSurvival(retryRes) {
		pkg.serialOnly.Store(true)
	}
	return retryRes
}

func runSingleCheck(ctx context.Context, pkg *InstrumentedPackage, r Result, cfg RunnerConfig) Result {
	pt := r.Point
	if ctx.Err() != nil {
		r.Canceled = true
		return r
	}
	r.Canceled = false
	if pkg.NoTests {
		r.Output = "package has no test files"
		r.Reason = ReasonNoTests
		r.Hint = r.Output
		return r
	}
	if pkg.Reached != nil && !pkg.Reached[pt.CheckID] {
		r.Output = "comparison not reached during baseline"
		r.Reason = ReasonUncovered
		r.Hint = "no test executed this comparison"
		return r
	}
	if b := r.Boundary; b != nil && b.Status == string(ReasonBoundaryMiss) {
		r.Output = "boundary a == b not reached during baseline"
		r.Reason = ReasonBoundaryMiss
		r.Hint = b.Hint
		return r
	}

	routedRun := pkg.routedRunFor(pt.CheckID, cfg.Run)
	if routedRun == "" {
		return execFullSuiteVerified(ctx, pkg, r, cfg)
	}

	totalStart := time.Now()
	routedRes, flipped, overlapped := pkg.runGuarded(false, func() (Result, bool) {
		return execCheckProcess(ctx, pkg, r, cfg, routedRun)
	})
	if routedRes.Canceled || routedRes.Err != nil || routedRes.TimedOut {
		return routedRes
	}
	if routedRes.Passed {
		if flipped {
			if overlapped && looksLikeContentionError(routedRes.Output) {
				retryRes, retryFlipped, _ := pkg.runGuarded(true, func() (Result, bool) {
					return execCheckProcess(ctx, pkg, r, cfg, routedRun)
				})
				if !isExecutableKill(retryRes) {
					if isCleanSurvival(retryRes) {
						pkg.serialOnly.Store(true)
					} else {
						return retryRes
					}
				} else if retryFlipped {
					retryRes.Duration = time.Since(totalStart)
					return retryRes
				} else {
					pkg.markRouteBroken(routedRun)
				}
			} else {
				return routedRes
			}
		} else if !overlapped {
			// The narrowed test subset failed in isolation before the active check
			// ever flipped (e.g., an order-dependent test relying on earlier setup).
			// Disable this narrowed route and re-verify against the full test suite.
			pkg.markRouteBroken(routedRun)
		}
	}
	// Either the narrowed subset passed (confirm against the full suite to avoid
	// any false-positive [weak-assertion] from cross-test assertions) or the
	// narrowed subset failed without flipping / under contention.
	fullRes := execFullSuiteVerified(ctx, pkg, r, cfg)
	fullRes.Duration = time.Since(totalStart)
	return fullRes
}

func execCheckProcess(ctx context.Context, pkg *InstrumentedPackage, r Result, cfg RunnerConfig, runFilter string) (Result, bool) {
	pt := r.Point
	start := time.Now()

	timeout := effectiveTimeout(pkg, cfg)
	testCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	var testlogPath string
	if cfg.CollectTestLog && pkg.TempDir != "" && !pkg.hasGap.Load() {
		testlogPath = pkg.nextTestLogPath(fmt.Sprintf("check.%d", pt.CheckID))
	}
	cmd := process.Command(testCtx, pkg.BinaryPath, testArgsWithOptions(timeout, cfg.Count, runFilter, cfg.Short, testlogPath)...)
	cmd.Dir = pkg.Dir
	var loopPath, flipPath string
	var loopBound, pkgLoopBound uint64
	if pkg.TempDir != "" {
		flipPath = pkg.nextScratchPath("flip", pt.CheckID)
	}
	if pkg.Baseline != nil && pkg.TempDir != "" {
		if hit, ok := pkg.Baseline[pt.CheckID]; ok && hit.CallBound > 0 {
			loopBound = hit.CallBound
			pkgLoopBound = pkg.PkgLoopBound
			if pkgLoopBound == 0 { //offby:skip -- memoization fast-path; recomputing packageCallBound yields identical value
				pkgLoopBound = packageCallBound(pkg.Baseline)
			}
			loopPath = pkg.nextScratchPath("loop", pt.CheckID)
		}
	}
	cmd.Env = append(os.Environ(),
		fmt.Sprintf("OFFBY_ID=%d", pt.CheckID),
		"OFFBY_PKG="+pkg.ImportPath,
		"OFFBY_HIT_FILE=",
		"OFFBY_HIT_PKG=",
		"OFFBY_TESTS_FILE=",
		"OFFBY_SITES_FILE=",
		fmt.Sprintf("OFFBY_LOOP_BOUND=%d", loopBound),
		fmt.Sprintf("OFFBY_PKG_LOOP_BOUND=%d", pkgLoopBound),
		"OFFBY_LOOP_FILE="+loopPath,
		"OFFBY_FLIP_FILE="+flipPath,
	)
	output, err := process.CombinedOutput(cmd, 64<<10)
	if testlogPath != "" {
		if logData, rerr := os.ReadFile(testlogPath); rerr == nil {
			pkg.recordCheckTestLog(logData, pt.CheckID)
		}
		_ = os.Remove(testlogPath)
	}

	loopDetected := false
	if loopPath != "" {
		if _, serr := os.Stat(loopPath); serr == nil {
			loopDetected = true
		}
		_ = os.Remove(loopPath)
	}
	flipped := false
	var flips []Flip
	if flipPath != "" {
		if _, serr := os.Stat(flipPath); serr == nil {
			flipped = true
		}
		if err == nil && ctx.Err() == nil && !loopDetected {
			if flipData, ferr := os.ReadFile(flipPath); ferr == nil {
				flips = ParseFlipRecords(flipData)
			}
		}
		_ = os.Remove(flipPath)
	}

	canceled := ctx.Err() != nil
	timedOut := !canceled && (loopDetected || errors.Is(testCtx.Err(), context.DeadlineExceeded))
	if timedOut && !loopDetected {
		pkg.markDeadlineTimeout()
	}

	r.Duration = time.Since(start)
	r.Output = string(output)
	r.TimedOut = timedOut
	r.Canceled = canceled
	if loopDetected && !canceled {
		if r.Output == "" {
			r.Output = "offby: infinite loop detected"
		} else {
			r.Output += "\noffby: infinite loop detected"
		}
	}
	var exitErr *exec.ExitError
	switch {
	case canceled:
	case timedOut:
	case err == nil:
		r.Flips = flips
		if pkg.Baseline != nil {
			r.Reason = ReasonWeakAssertion
			r.Hint = formatWeakAssertionHint(pt, flips)
		}
	case errors.As(err, &exitErr):
		if !exitErr.ProcessState.Exited() {
			r.Err = err
		} else {
			r.Passed = true
		}
	default:
		r.Err = err
	}
	return r, flipped
}

const maxPackageCallBound uint64 = 1 << 50

func packageCallBound(baseline map[int]BaselineHit) uint64 {
	var total uint64
	for _, h := range baseline {
		if h.CallBound >= maxPackageCallBound || total >= maxPackageCallBound-h.CallBound { //offby:skip
			return maxPackageCallBound
		}
		total += h.CallBound
	}
	return total
}
