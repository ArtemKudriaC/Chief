fn main() {
    // cargo run needs the same microphone usage description as the app bundle.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        let manifest_dir =
            std::path::PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
        let path = manifest_dir.join("Info.plist");
        println!("cargo:rerun-if-changed={}", path.display());
        for argument in [
            "-sectcreate",
            "__TEXT",
            "__info_plist",
            path.to_str().unwrap(),
        ] {
            println!("cargo:rustc-link-arg=-Xlinker");
            println!("cargo:rustc-link-arg={argument}");
        }

        // Compile the lightweight in-process macOS Vision OCR Objective-C bridge.
        let bridge = manifest_dir.join("src/os/vision_ocr_bridge.m");
        println!("cargo:rerun-if-changed={}", bridge.display());
        cc::Build::new()
            .file(&bridge)
            .flag("-fobjc-arc")
            .compile("chief_vision_ocr");
        for framework in ["Vision", "CoreGraphics", "ImageIO", "Foundation", "CoreText"] {
            println!("cargo:rustc-link-lib=framework={framework}");
        }
    }
    tauri_build::build()
}
