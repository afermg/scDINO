{
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    systems.url = "github:nix-systems/default";
    flake-utils.url = "github:numtide/flake-utils";
    flake-utils.inputs.systems.follows = "systems";
    nahual-flake.url = "github:afermg/nahual";
    nahual-flake.inputs.nixpkgs.follows = "nixpkgs";
  };

  outputs = {
    self,
    nixpkgs,
    flake-utils,
    ...
  } @ inputs:
    flake-utils.lib.eachDefaultSystem (
      system: let
        pkgs = import nixpkgs {
          inherit system;
          config = {
            allowUnfree = true;
            cudaSupport = true;
          };
        };
        python_with_pkgs = pkgs.python3.withPackages (pp: [
          inputs.nahual-flake.packages.${system}.nahual
          pp.torch
          pp.torchvision
          pp.numpy
          pp.pillow
        ]);
        runServer = pkgs.writeScriptBin "nahual-scdino" ''
          #!${pkgs.bash}/bin/bash
          exec ${python_with_pkgs}/bin/python ${self}/server.py \
            "''${1:-tcp://0.0.0.0:5555}"
        '';
        scdinoApp = {
          type = "app";
          program = "${runServer}/bin/nahual-scdino";
        };
      in
        with pkgs; rec {
          packages = pkgs.lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux {
            oci-image = import ./nix/oci-image.nix {
              inherit pkgs;
              name = "scdino";
              title = "Nahual scDINO";
              description = "scDINO vision transformer inference served through Nahual";
              source = "https://github.com/afermg/scDINO";
              revision = self.rev or self.dirtyRev or "unknown";
              server = runServer;
              entrypoint = scdinoApp.program;
            };
          };
          inherit python_with_pkgs;
          scripts.runServer = runServer;
          apps = rec {
            scdino = scdinoApp;
            default = scdino;
          };
          devShells.default = mkShell {
            packages = [
              python_with_pkgs
              pkgs.cudaPackages.cudatoolkit
            ];
            shellHook = ''
              export PYTHONPATH=${python_with_pkgs}/${python_with_pkgs.sitePackages}:$PYTHONPATH
            '';
          };
        }
    );
}
