fn main() {
    // cargo run needs the same microphone usage description as the app bundle.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        let path = std::path::PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap())
            .join("Info.plist");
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
    }
    tauri_build::build()
}
