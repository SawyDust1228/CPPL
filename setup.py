"""Build and package the pinned Yosys and ABC sources with CPPL."""

from pathlib import Path
import os
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist


ROOT = Path(__file__).resolve().parent
YOSYS_PATH = Path("3rdparty/yosys")
YOSYS_SOURCE = ROOT / YOSYS_PATH
RUNTIME_PATH = Path("cppl/yosys")
RUNTIME_FILES = ("bin/yosys", "bin/yosys-abc", "share/yosys/techmap.v")


def ensure_yosys_sources():
    if not all((path / "Makefile").is_file() for path in (YOSYS_SOURCE, YOSYS_SOURCE / "abc")):
        if (ROOT / ".git").exists():
            subprocess.run(
                ["git", "submodule", "update", "--init", "--recursive", "--", YOSYS_PATH.as_posix()],
                cwd=ROOT, check=True,
            )
        if not all((path / "Makefile").is_file() for path in (YOSYS_SOURCE, YOSYS_SOURCE / "abc")):
            raise RuntimeError("The Yosys and ABC sources are required. Use a complete CircuitPPL source distribution.")


def build_yosys(destination: Path):
    ensure_yosys_sources()
    make = shutil.which("make")
    if not make:
        raise RuntimeError("A source install requires GNU Make and the Yosys build prerequisites listed in the README.")
    jobs = int(os.environ.get("CPPL_YOSYS_JOBS", min(os.cpu_count() or 1, 4)))
    if jobs < 1:
        raise ValueError("CPPL_YOSYS_JOBS must be a positive integer.")

    scratch = ROOT / "build"
    scratch.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="yosys-", dir=scratch) as directory:
        work = Path(directory) / "obj"
        work.mkdir()
        source_makefile = Path(os.path.relpath(YOSYS_SOURCE / "Makefile", work)).as_posix()
        subprocess.run(
            [make, "-f", source_makefile, f"-j{jobs}",
             "PREFIX=/usr/local", "DESTDIR=../install", "install"],
            cwd=work, check=True,
        )
        staged = work.parent / "install/usr/local"
        binary_dir = destination / "bin"
        binary_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(staged / "share/yosys", destination / "share/yosys", dirs_exist_ok=True)
        shutil.copy2(YOSYS_SOURCE / "COPYING", destination / "LICENSE-yosys")
        shutil.copy2(YOSYS_SOURCE / "abc/copyright.txt", destination / "LICENSE-abc")
        for binary in ("yosys-abc", "yosys"):
            shutil.copy2(staged / "bin" / binary, binary_dir / binary)


class BuildPython(build_py):
    def run(self):
        if sys.platform != "linux":
            raise RuntimeError("Installing CircuitPPL with Yosys from source requires Linux.")
        super().run()
        runtime = ROOT / RUNTIME_PATH
        if not all((runtime / path).is_file() for path in RUNTIME_FILES):
            build_yosys(runtime)
        if not self.editable_mode:
            shutil.copytree(runtime, Path(self.build_lib) / RUNTIME_PATH, dirs_exist_ok=True)


class SourceDistribution(sdist):
    def run(self):
        ensure_yosys_sources()
        super().run()

    def make_release_tree(self, base_dir, files):
        super().make_release_tree(base_dir, files)
        for source in (YOSYS_SOURCE, YOSYS_SOURCE / "abc"):
            if not (source / ".git").exists():
                continue
            revision = subprocess.check_output(
                ["git", "-C", str(source), "rev-parse", "--short=9", "HEAD"], text=True,
            ).strip()
            stamp = Path(base_dir) / source.relative_to(ROOT) / ".gitcommit"
            # Setuptools can hard-link source files into the archive staging tree.
            stamp.unlink(missing_ok=True)
            stamp.write_text(revision + "\n", encoding="ascii")


class NativeDistribution(Distribution):
    def has_ext_modules(self):
        return True


class PlatformWheel(bdist_wheel):
    def get_tag(self):
        _, _, platform = super().get_tag()
        return "py3", "none", platform


setup(
    distclass=NativeDistribution,
    cmdclass={"build_py": BuildPython, "sdist": SourceDistribution, "bdist_wheel": PlatformWheel},
)
