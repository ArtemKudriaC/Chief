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

        // Compile the lightweight in-process macOS Vision OCR & ScreenCaptureKit Objective-C bridges.
        let vision_bridge = manifest_dir.join("src/os/vision_ocr_bridge.m");
        println!("cargo:rerun-if-changed={}", vision_bridge.display());
        cc::Build::new()
            .file(&vision_bridge)
            .flag("-fobjc-arc")
            .compile("chief_vision_ocr");

        let sc_bridge = manifest_dir.join("src/os/live_capture_bridge.m");
        println!("cargo:rerun-if-changed={}", sc_bridge.display());
        cc::Build::new()
            .file(&sc_bridge)
            .flag("-fobjc-arc")
            .compile("chief_live_capture");

        for framework in [
            "Vision",
            "CoreGraphics",
            "ImageIO",
            "Foundation",
            "CoreText",
            "ScreenCaptureKit",
            "CoreMedia",
            "CoreVideo",
            "IOSurface",
        ] {
            println!("cargo:rustc-link-lib=framework={framework}");
        }
    }
    tauri_build::build()
}
