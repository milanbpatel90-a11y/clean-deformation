#!/usr/bin/env python3
"""Run complete regression test suite with timing and metrics reporting."""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


def run_pytest(args_list):
    """Run pytest with specified arguments and return results."""
    cmd = [sys.executable, "-m", "pytest"] + args_list
    
    start_time = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True)
    duration = time.time() - start_time
    
    return {
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "duration_seconds": duration
    }


def parse_pytest_output(output):
    """Parse pytest output to extract test counts."""
    import re
    
    # Look for patterns like "178 passed" or "5 failed, 173 passed"
    passed_match = re.search(r'(\d+) passed', output)
    failed_match = re.search(r'(\d+) failed', output)
    skipped_match = re.search(r'(\d+) skipped', output)
    error_match = re.search(r'(\d+) error', output)
    
    return {
        "passed": int(passed_match.group(1)) if passed_match else 0,
        "failed": int(failed_match.group(1)) if failed_match else 0,
        "skipped": int(skipped_match.group(1)) if skipped_match else 0,
        "errors": int(error_match.group(1)) if error_match else 0
    }


def extract_failed_tests(output):
    """Extract list of failed test names from pytest output."""
    import re
    
    failed_tests = []
    
    # Look for "FAILED tests/path/to/test.py::test_name - ..."
    failed_pattern = re.compile(r'FAILED\s+([\w/\.]+::[\w]+)')
    for match in failed_pattern.finditer(output):
        failed_tests.append(match.group(1))
    
    return failed_tests


def run_coverage():
    """Attempt to run pytest with coverage and return coverage percentage."""
    try:
        cmd = [sys.executable, "-m", "pytest", "--cov=backend", "--cov-report=term-missing", "-q"]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        
        # Parse coverage output
        import re
        coverage_match = re.search(r'TOTAL\s+\d+\s+\d+\s+(\d+)%', result.stdout)
        if coverage_match:
            return int(coverage_match.group(1))
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
    
    return None


def main():
    parser = argparse.ArgumentParser(description="Run regression test suite with metrics")
    parser.add_argument("--output", type=str, help="Output JSON file path")
    parser.add_argument("--baseline", type=int, default=178, help="Baseline test count")
    parser.add_argument("--with-coverage", action="store_true", help="Run coverage analysis")
    parser.add_argument("--integration-only", action="store_true", help="Run only integration tests")
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("REGRESSION TEST SUITE")
    print("=" * 70)
    
    report = {
        "timestamp": datetime.now().isoformat(),
        "baseline_test_count": args.baseline,
        "test_runs": []
    }
    
    # Run main test suite
    if not args.integration_only:
        print("\n[1/3] Running main test suite...")
        main_result = run_pytest(["-q", "-rs", "--tb=short"])
        main_counts = parse_pytest_output(main_result["stdout"] + main_result["stderr"])
        
        print(f"  Passed: {main_counts['passed']}")
        print(f"  Failed: {main_counts['failed']}")
        print(f"  Skipped: {main_counts['skipped']}")
        print(f"  Duration: {main_result['duration_seconds']:.1f}s")
        
        report["test_runs"].append({
            "name": "main_suite",
            "counts": main_counts,
            "duration_seconds": main_result["duration_seconds"],
            "failed_tests": extract_failed_tests(main_result["stdout"] + main_result["stderr"])
        })
    
    # Run integration tests
    print("\n[2/3] Running integration tests...")
    integration_result = run_pytest(["tests/integration/", "-v", "--tb=short", "--durations=20"])
    integration_counts = parse_pytest_output(integration_result["stdout"] + integration_result["stderr"])
    
    print(f"  Passed: {integration_counts['passed']}")
    print(f"  Failed: {integration_counts['failed']}")
    print(f"  Skipped: {integration_counts['skipped']}")
    print(f"  Duration: {integration_result['duration_seconds']:.1f}s")
    
    report["test_runs"].append({
        "name": "integration_tests",
        "counts": integration_counts,
        "duration_seconds": integration_result["duration_seconds"],
        "failed_tests": extract_failed_tests(integration_result["stdout"] + integration_result["stderr"])
    })
    
    # Run with durations to identify slow tests
    print("\n[3/3] Analyzing test performance...")
    durations_result = run_pytest(["--durations=10", "-q"])
    
    # Compute overall metrics
    total_passed = sum(r["counts"]["passed"] for r in report["test_runs"])
    total_failed = sum(r["counts"]["failed"] for r in report["test_runs"])
    total_skipped = sum(r["counts"]["skipped"] for r in report["test_runs"])
    total_tests = total_passed + total_failed + total_skipped
    total_duration = sum(r["duration_seconds"] for r in report["test_runs"])
    
    test_pass_rate = (total_passed / total_tests * 100) if total_tests > 0 else 0
    test_count_increase = total_tests - args.baseline
    
    report["summary"] = {
        "total_tests": total_tests,
        "total_passed": total_passed,
        "total_failed": total_failed,
        "total_skipped": total_skipped,
        "test_pass_rate": round(test_pass_rate, 2),
        "test_count_increase": test_count_increase,
        "total_duration_seconds": round(total_duration, 2),
        "baseline_test_count": args.baseline
    }
    
    # Run coverage if requested
    if args.with_coverage:
        print("\n[Coverage] Running coverage analysis...")
        coverage_pct = run_coverage()
        if coverage_pct is not None:
            report["summary"]["coverage_percentage"] = coverage_pct
            print(f"  Coverage: {coverage_pct}%")
    
    # Print summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Total tests: {total_tests} (baseline: {args.baseline}, increase: {test_count_increase:+d})")
    print(f"Passed: {total_passed}")
    print(f"Failed: {total_failed}")
    print(f"Skipped: {total_skipped}")
    print(f"Pass rate: {test_pass_rate:.1f}%")
    print(f"Total duration: {total_duration:.1f}s")
    
    if report["summary"].get("coverage_percentage"):
        print(f"Coverage: {report['summary']['coverage_percentage']}%")
    
    # Write report
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)
        
        print(f"\nReport written to: {output_path}")
    
    # Exit with failure if any tests failed
    if total_failed > 0:
        print(f"\n❌ {total_failed} test(s) failed")
        sys.exit(1)
    else:
        print("\n✅ All tests passed")
        sys.exit(0)


if __name__ == "__main__":
    main()
