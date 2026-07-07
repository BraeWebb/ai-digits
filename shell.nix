{pkgs ? import <nixpkgs> {}}:

pkgs.mkShell {
  buildInputs = with pkgs; [
    # Use whatever Python version is available in your nixpkgs
    python3

    # System libraries needed for scipy/numpy/gensim
    stdenv.cc.cc.lib
    zlib
    glibc
  ];

  shellHook = ''
    # Create a virtual environment if it doesn't exist
    if [ ! -d .venv ]; then
      echo "Creating virtual environment..."
      python -m venv .venv
    fi

    source .venv/bin/activate

    # Install Python packages via pip (let pip handle all dependencies)
    echo "Installing Python packages..."
    pip install --upgrade pip > /dev/null 2>&1
    pip install -q flask flask-cors 2>&1 | grep -v "already satisfied" || true

    echo ""
    echo "========================================="
    echo "NixOS environment ready!"
    echo "========================================="
    echo ""
    echo "Quick Start:"
    echo "  ./run_server_sandbox.sh     - Instant start (no ML libraries needed)"
    echo ""
    echo "Full Mode (requires download):"
    echo "  pip install gensim numpy    - Install ML libraries (one-time)"
    echo "  ./run_server.sh             - Run with real embeddings"
    echo ""
  '';

  # Set library path for dynamic linking
  LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
    pkgs.stdenv.cc.cc.lib
    pkgs.zlib
    pkgs.glibc
  ];
}
