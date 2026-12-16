import importlib.util
import os
import subprocess
import sys
from pathlib import Path


def libomp_dependencies(otool_output: str) -> list[str]:
    """Return libomp.dylib install names, skipping the file's own name on line one."""
    dependencies = []
    for line in otool_output.splitlines()[1:]:
        install_name = line.strip().split(" (", 1)[0]
        if os.path.basename(install_name) == "libomp.dylib":
            dependencies.append(install_name)
    return dependencies


def main() -> int:
    if sys.platform != "darwin":
        print("not macOS, nothing to do")
        return 0

    packages = {}
    for name in ("torch", "faiss", "implicit", "xgboost"):
        spec = importlib.util.find_spec(name)
        missing_package = spec is None or not spec.submodule_search_locations
        if missing_package:
            print(f"missing package: {name}")
            return 1
        packages[name] = Path(spec.submodule_search_locations[0])

    target = packages["torch"] / "lib" / "libomp.dylib"
    if not target.is_file():
        print(f"missing OpenMP runtime: {target}")
        return 1

    changed = False
    for name in ("faiss", "implicit", "xgboost"):
        package_dir = packages[name]
        for file in sorted(package_dir.rglob("*")):
            is_library = (
                file.is_file() and file.suffix in {".so", ".dylib"} and file.name != "libomp.dylib"
            )
            if not is_library:
                continue
            result = subprocess.run(
                ["otool", "-L", str(file)], check=True, capture_output=True, text=True
            )
            desired = "@loader_path/" + os.path.relpath(target, file.parent)
            dependencies = libomp_dependencies(result.stdout)
            rewritten = False
            for dep in dependencies:
                if dep == desired:
                    continue
                subprocess.run(
                    ["install_name_tool", "-change", dep, desired, str(file)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                print(f"{name}/{file.relative_to(package_dir)}: {dep} -> {desired}")
                rewritten = True
                changed = True
            if not dependencies:
                continue
            verification = subprocess.run(
                ["codesign", "--verify", str(file)],
                check=False,
                capture_output=True,
                text=True,
            )
            needs_signing = rewritten or verification.returncode != 0
            if needs_signing:
                subprocess.run(
                    ["codesign", "--force", "--sign", "-", str(file)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                if not rewritten:
                    print(f"{name}/{file.relative_to(package_dir)}: re-signed")
                changed = True

    for name in ("faiss", "implicit", "xgboost"):
        package_dir = packages[name]
        for file in sorted(package_dir.rglob("libomp.dylib")):
            if file.is_file():
                file.unlink()
                print(f"removed {name}/{file.relative_to(package_dir)}")
                changed = True

    if not changed:
        print("already unified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
