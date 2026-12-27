import subprocess
import sys
from unittest.mock import patch

import pytest

from promptlint.utils import _patterns
from promptlint.utils.text import compile_pattern

_CHARS = "".join(chr(0x100 + 2 * i) for i in range(200))
_LARGE_SET = "(?:" + "(?:" * 8 + f"(?:[{_CHARS}]?|[{_CHARS}]?)" + "){2}" * 8 + "){3}"


@pytest.mark.parametrize(
    ("pattern", "sample"),
    [
        (r"(\d{1,3}\.){3}\d{1,3}", "192.168.1.1"),
        (r"(foo|bar)+", "foobar"),
        (r"(?:yes|no){1,3}", "yesnoyes"),
        (r"([+*])+", "+*+"),
        (r"(\+)+", "++"),
        (r"(\w{1,5}-){2}\w{1,5}", "a-ab-abc"),
        (r"(a+b) +", "aab  "),
        (r"\{12345\}[{23456}]", "{12345}3"),
        (r"(?:a{10}){100}", "a" * 1000),
        (r"(?=x)(x)?(?(1)y|z)", "xy"),
        (r"(?:http|https)+", "httpshttp"),
        (r"(?:foo|foobar)+", "foobarfoo"),
        (r"(?:cat|cats)+", "catscat"),
        (r"(?:Mr|Mrs)+", "MrMrs"),
        (r"(?:/api|/api/v2)+", "/api/api/v2"),
        (r"(?:, |,)+", ", ,"),
        (r"(?x: [# ] \# (?-x: #) )", "## #"),
        ("(?x) a # ) {9000}\n { 1 , 3 }? (?#ok) b", "aab"),
        (r"(?P<word>\w+)-(?P=word)", "test-test"),
        (r"[\]{}()]+[]a]\N{SPACE}", "]}(] "),
        (r"[\[:]{2,}", "[:"),
        (r"(?x)\# (?:[a-z]){2} # ignore this {9999}", "#xy"),
    ],
)
def test_safe_patterns(pattern, sample):
    assert compile_pattern(pattern).fullmatch(sample, timeout=0.1)


@pytest.mark.parametrize("pattern", [r"^a+a+$", r"^(a|aa)+$", r"^((a|aa)x?)+$"])
def test_runtime_budget_for_backtracking(monkeypatch, pattern):
    from promptlint.core import Constraint
    from promptlint.evaluators import constraints

    monkeypatch.setattr(constraints, "MATCH_TIMEOUT", 0.001)
    rule = Constraint("bounded", "", rules={"type": "regex", "pattern": pattern})
    result = constraints.evaluate_constraint("a" * 65000 + "!", rule)
    assert result.score == 0 and "timed out" in result.details["error"]


def test_reject_expansion_in_bounded_subprocess():
    # Bound the test process even if a future regression reaches native compilation.
    assert len(_LARGE_SET) == 474
    subprocess.run(
        [
            sys.executable,
            "-W",
            "error",
            "-c",
            """
import sys
import regex
# A functioning public engine must suffice to import PromptLint.
sys.modules["regex._regex_core"] = None
from promptlint.utils.text import compile_pattern
if sys.platform.startswith("linux"):
    import resource
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    limit = 96 * 1024**2
    if soft == resource.RLIM_INFINITY or soft > limit:
        resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
    baseline = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
for pattern in sys.argv[1:]:
    try:
        compile_pattern(pattern)
    except ValueError as exc:
        assert str(exc) in ("pattern repeat limit exceeded", "pattern expansion limit exceeded")
    else:
        raise AssertionError(pattern)
if sys.platform.startswith("linux"):
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - baseline < 8 * 1024
""",
            _LARGE_SET,
            r"((((?:a{1000})x?){1000})x?){1000}",
            r"((?:a{1000})x?){1000}",
            r"((?:a{1000}b{1000})x?){1000}",
            r"(?:(?:a{1000})x?){1000}" * 4,
        ],
        check=True,
        timeout=3,
    )


@pytest.mark.parametrize(
    "pattern",
    [
        r"(?x)(?:a{ 100 }){ 11 }",
        r"(?:[+*]{101}\)){10}",
        r"(?:(?=a{51})b){20}",
        r"(a)?(?(1)z|(?:b{30}){40})",
        r"(?:(?:a{10}){10}){11,}",
        r"(?:a{,101}|b){10}",
        r"a{1000}b{1000}c{1000}",
        r"a{e}",
        r"[a[:digit:]]",
        r"(?:unfinished",
        r"(?R)",
        r"\p{Letter}",
        r"a{}",
        r"(?x)a{ 5, 2 }",
        "(?x)(?:a # fake )\n { 1 # comment\n 00 }) {11}",
        r"(?x:(?:a(?#note){ 1 0 0 }){11})",
        r"(?:(?-x:[()]{40})){30}",
        _LARGE_SET,
        f"[{_CHARS}]{{10}}",
        "(?:" * 9 + "a" + "){2}" * 9,
        r"(?:a+)+$",
    ],
)
def test_reject_before_native_compilation(pattern):
    with patch.object(_patterns.regex, "compile") as native, pytest.raises(ValueError):
        compile_pattern(pattern)
    native.assert_not_called()


def test_compiler_guards():
    with patch.object(_patterns.regex, "compile", side_effect=TimeoutError):
        with pytest.raises(ValueError, match="compilation limit"):
            compile_pattern("compiler-timeout")
    with patch.object(_patterns.regex, "compile") as native:
        native.return_value.__sizeof__.return_value = 2**21
        with pytest.raises(ValueError, match="too large"):
            compile_pattern("compiler-memory")
        assert native.call_args.kwargs == {"cache_pattern": False}
