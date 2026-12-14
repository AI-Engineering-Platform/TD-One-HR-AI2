"""The eval run's 0-100% progress bar."""

from __future__ import annotations

import io

import pytest

from project.pipeline.progress import Progress


class Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_a_file_gets_one_line_per_tenth_and_the_bar_ends_at_100() -> None:
    out = io.StringIO()
    progress = Progress(20, stream=out, width=10)
    progress.show("Answering", force=True)
    for _ in range(19):
        progress.step("Answering")
    progress.finish()
    lines = out.getvalue().splitlines()
    assert lines[0].startswith("Answering [..........]   0%  0/20")
    assert [line.split("]")[1].split()[0] for line in lines] == [
        "0%", "10%", "20%", "30%", "40%", "50%", "60%", "70%", "80%", "90%", "100%",
    ]
    assert lines[-1].startswith("Done      [##########] 100%  20/20")


def test_a_terminal_redraws_one_line() -> None:
    out = Terminal()
    progress = Progress(4, stream=out, width=4)
    progress.step("Grading")
    assert out.getvalue() == "\r" + progress.line("Grading")
    assert "[#...]  25%  1/4" in out.getvalue() and "left" in out.getvalue()
    progress.finish()
    assert out.getvalue().endswith("\n")


def test_counting_advances_even_when_the_call_fails() -> None:
    progress = Progress(3, stream=io.StringIO())
    double = progress.counting(lambda x: 2 * x, "Answering")
    assert double(2) == 4

    def boom() -> None:
        raise RuntimeError("model down")

    with pytest.raises(RuntimeError):
        progress.counting(boom, "Answering")()
    assert progress.done == 2
    progress.step("x")
    progress.step("x")
    assert progress.done == 3  # never past the total
