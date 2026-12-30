# SPDX-License-Identifier: MIT
# Homebrew formula template for wasmulator (Pure Rust CLI, Full TUI & Local Native Bridge).
# Tagged releases built by `.github/workflows/release.yml` render a release-ready copy of
# this formula populated with the exact version and platform SHA-256 digests from
# `wasmulator-v<version>-SHA256SUMS.txt`.

class Wasmulator < Formula
  desc "Clean-room, MIT-licensed multi-system emulator CLI, TUI, and Local Native Bridge"
  homepage "https://github.com/luuvish/wasmulator"
  version "0.1.0"
  license "MIT"

  on_macos do
    on_arm do
      url "https://github.com/luuvish/wasmulator/releases/download/v#{version}/wasmulator-v#{version}-aarch64-apple-darwin.tar.gz"
      sha256 "REPLACE_WITH_AARCH64_APPLE_DARWIN_SHA256"
    end

    on_intel do
      url "https://github.com/luuvish/wasmulator/releases/download/v#{version}/wasmulator-v#{version}-x86_64-apple-darwin.tar.gz"
      sha256 "REPLACE_WITH_X86_64_APPLE_DARWIN_SHA256"
    end
  end

  on_linux do
    on_arm do
      url "https://github.com/luuvish/wasmulator/releases/download/v#{version}/wasmulator-v#{version}-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "REPLACE_WITH_AARCH64_UNKNOWN_LINUX_GNU_SHA256"
    end

    on_intel do
      url "https://github.com/luuvish/wasmulator/releases/download/v#{version}/wasmulator-v#{version}-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "REPLACE_WITH_X86_64_UNKNOWN_LINUX_GNU_SHA256"
    end
  end

  def install
    bin.install "wasmulator"
    doc.install "README.md" if File.exist?("README.md")
    prefix.install "LICENSE" if File.exist?("LICENSE")
  end

  def caveats
    <<~EOS
      Launch the Local Native Bridge on strict loopback (127.0.0.1:17890):
        wasmulator bridge --roms-dir ~/roms --saves-dir ~/saves

      For Safari or browsers blocking HTTPS -> ws://127.0.0.1 loopback connections,
      serve apps/web locally on http://localhost:17890 (with COOP/COEP headers):
        wasmulator bridge --serve-web --roms-dir ~/roms --saves-dir ~/saves

      Zero proprietary BIOS, ROMs, or cryptographic keys are bundled.
    EOS
  end

  test do
    assert_match "wasmulator", shell_output("#{bin}/wasmulator --help")
    assert_match "bridge", shell_output("#{bin}/wasmulator bridge --help")
  end
end
