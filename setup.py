from pathlib import Path

from setuptools import find_packages, setup
from wheel.bdist_wheel import bdist_wheel

ROOT = Path(__file__).parent
README = ROOT / "README.md"
CORE_REQUIREMENTS = [
    line.strip()
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    if line.strip() and not line.lstrip().startswith("#")
]


class PlatformWheel(bdist_wheel):
    """The bundled FANMOD executables are native data, not Python extensions."""

    def finalize_options(self):
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self):
        # Python source has no CPython ABI dependency, but native resources must
        # not be advertised as a platform-independent wheel.
        _, _, platform_tag = super().get_tag()
        return "py3", "none", platform_tag

setup(
    name="cism",
    version="0.1.0",
    cmdclass={"bdist_wheel": PlatformWheel},
    description="Context-dependent Identification of Spatial Motifs",
    long_description=README.read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    python_requires=">=3.9",
    packages=find_packages(include=[
        "cism", "cism.*", "pairwise", "pairwise.*",
        "analysis", "analysis.*", "multi_class", "multi_class.*",
    ]) + [
        # Existing script collections without __init__.py are namespace packages.
        "analysis.cism_robustness_revision", "analysis.patient_level_validation",
        "multi_class.reporting",
    ],
    py_modules=["motif_hits_from_csv"],
    include_package_data=True,
    package_data={
        "analysis": ["paths.example.json"],
        "cism": [
            "FANMOD_binaries/*",
            "FANMOD_binaries/**/*",
        ],
        "analysis.smore_comparison": [
            "presets/*.json", "*.m", "smore_matlab_shims/*.m", "THIRD_PARTY_NOTICES.md",
        ],
        "analysis.marker_ownership": ["macrophage_motifs.json"],
    },
    install_requires=CORE_REQUIREMENTS,
    extras_require={
        "analysis": ["numpy>=1.24", "pandas>=2.0", "scipy>=1.10",
                     "numba>=0.60", "pyarrow>=12", "Pillow>=10"],
        "clustering": ["umap-learn>=0.5"],
        "notebooks": ["ipython>=8", "ipykernel>=6", "nbformat>=5"],
        "interactive": ["plotly>=5"],
        "dev": ["pytest>=7"],
    },
    zip_safe=False,
)
