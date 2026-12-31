{
  description = "Kyojin V2: one OpenAI-compatible server for every pack (kyojin_core)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  # Pure-Python package + dev shell. The GPU stacks (ROCm / CUDA torch, MLX) come from the user's environment: this flake does not
  # pin a GPU torch. `nix flake check` builds the package and runs the CPU test subset of the tools (no GPU, no torch).
  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs { inherit system; };
        py = pkgs.python312;
        pp = py.pkgs;
        kyojin-core = pp.buildPythonPackage {
          pname = "kyojin-core";
          version = (builtins.fromTOML (builtins.readFile ./pyproject.toml)).project.version;
          pyproject = true;
          src = ./.;
          build-system = [ pp.setuptools ];
          # Exactly [project].dependencies (tests/tools/test_packaging.py checks it). No extras: nixpkgs' safetensors / huggingface-hub
          # pull torch + triton into the closure, which the binary cache does not carry (a from-source LLVM build).
          dependencies = [ pp.numpy pp.pillow pp.jinja2 pp.tokenizers pp.pyyaml ];
          nativeCheckInputs = [ pp.pytestCheckHook pp.pyyaml ];
          enabledTestPaths = [ "tests/tools/test_matrix_table.py" "tests/tools/test_packaging.py" "tests/tools/test_license_deps.py" ];
          pythonImportsCheck = [ "kyojin_core" "kyojin_core.chat" ];
        };
      in {
        packages.default = kyojin-core;
        packages.kyojin-core = kyojin-core;
        checks.default = kyojin-core;
        devShells.default = pkgs.mkShell {
          packages = [ (py.withPackages (p: [ p.numpy p.pillow p.jinja2 p.tokenizers p.pytest p.pyyaml ])) pkgs.ninja ];
          shellHook = ''export PYTHONPATH=$PWD''${PYTHONPATH:+:$PYTHONPATH}'';
        };
        formatter = pkgs.nixpkgs-fmt;
      });
}
