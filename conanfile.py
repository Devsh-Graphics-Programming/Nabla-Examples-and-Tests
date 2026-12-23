import os

from conan import ConanFile
from conan.tools.cmake import CMakeToolchain, CMakeConfigDeps, CMake, cmake_layout
from conan.tools.files import copy
from conan.tools.scm import Git

class NablaExamplesConan(ConanFile):
    name = "nabla-examples"
    required_conan_version = ">=2.32"

    settings = "os", "arch", "compiler", "build_type"

    tool_requires = (
        "cmake/[>=4.2]",
    )

    options = {
        "nabla_branch": ["ANY"]
    }
    default_options = {
        "nabla_branch": "master"
    }

    def layout(self):
        cmake_layout(self)

    def requirements(self):
        nabla_branch = "conan_migration"
        # TODO: take branch name from where?
        self.requires(f"nabla/develop-{nabla_branch}", options={"nsc_mode": "source"})

        self.requires("argparse/[>3.0]")
        self.requires("nlohmann_json/[>3.10.4]")
        self.requires("portable-file-dialogs/[>=0.1.0]")
        self.requires("renderdoc/[>=1.46]")

    def generate(self):
        tc = CMakeToolchain(self)
        tc.user_presets_path = False
        tc.generate()

        deps = CMakeConfigDeps(self)
        deps.generate()

    def build(self):
        cmake = CMake(self)
        cmake.configure()
        cmake.build()

    def package(self):
        # copy(self, "LICENSE*", src=self.source_folder, dst=os.path.join(self.package_folder, "licenses"))
        cmake = CMake(self)
        cmake.install()
