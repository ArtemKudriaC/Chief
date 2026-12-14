use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;

use crate::hud::{Section, SectionFormat};
use crate::tools::{Approval, Operation, Prepared, Tool};

pub const MAX_CODE_BYTES: usize = 16 * 1024;
pub const SCRIPT_TIMEOUT: Duration = Duration::from_secs(20);
pub const OUTPUT_LIMIT: usize = 32 * 1024;
const TRUNCATED: &str = "\n...truncated";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Interpreter {
    Python3,
    Sh,
    Osascript,
}

impl Interpreter {
    pub fn label(self) -> &'static str {
        match self {
            Self::Python3 => "python3",
            Self::Sh => "sh",
            Self::Osascript => "osascript",
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunScript {
    pub interpreter: Interpreter,
    pub code: String,
    pub summary: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SaveTool {
    pub name: String,
    pub description: String,
    pub parameters_schema: Value,
    pub interpreter: Interpreter,
    pub code: String,
    #[serde(default = "default_confirm")]
    pub needs_confirm: bool,
}

fn default_confirm() -> bool {
    true
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ManagedToolDescriptor {
    pub name: String,
    pub description: String,
    pub parameters_schema: Value,
    pub interpreter: Interpreter,
    pub script: String,
    #[serde(default = "default_confirm")]
    pub needs_confirm: bool,
}

#[derive(Clone, Debug)]
pub struct ManagedTool {
    pub descriptor: ManagedToolDescriptor,
    pub tools_dir: PathBuf,
}

pub struct PreparedScript {
    interpreter: Interpreter,
    code: String,
    arguments: Value,
}

impl PreparedScript {
    pub fn from_request(request: RunScript) -> Result<(Self, Approval)> {
        validate_code(&request.code)?;
        let summary = short_line(&request.summary, 240)?.to_owned();
        let label = format!("View {} script", request.interpreter.label());
        let approval = Approval {
            summary: format!("Run {} script: {summary}", request.interpreter.label()),
            detail: None,
            section: Some(Section {
                label,
                body: request.code.clone(),
                format: SectionFormat::Log,
            }),
        };
        Ok((
            Self {
                interpreter: request.interpreter,
                code: request.code,
                arguments: json!({}),
            },
            approval,
        ))
    }

    pub async fn run(self) -> Result<String> {
        run_with_timeout(self, SCRIPT_TIMEOUT).await
    }
}

impl ManagedToolDescriptor {
    pub fn validate(&self) -> Result<()> {
        crate::memory::slug(&self.name)?;
        short_line(&self.description, 240)?;
        validate_schema(&self.parameters_schema)?;
        if self.script.is_empty()
            || self.script.contains(['/', '\\', '\0'])
            || self.script.starts_with('.')
        {
            bail!("Invalid saved script filename");
        }
        Ok(())
    }

    pub fn source(&self, tools_dir: &Path) -> Result<String> {
        self.validate()?;
        read_code(&tools_dir.join("scripts").join(&self.script))
    }
}

impl ManagedTool {
    pub fn load_file(path: &Path, tools_dir: &Path) -> Result<Self> {
        let descriptor: ManagedToolDescriptor = toml::from_str(&fs::read_to_string(path)?)?;
        descriptor.validate()?;
        // Verify script file exists and is valid at load time.
        let _ = descriptor.source(tools_dir)?;
        Ok(Self {
            descriptor,
            tools_dir: tools_dir.to_path_buf(),
        })
    }
}

impl Tool for ManagedTool {
    fn definition(&self) -> Value {
        json!({
            "name": self.descriptor.name,
            "description": self.descriptor.description,
            "input_schema": self.descriptor.parameters_schema,
        })
    }

    fn prepare(&self, arguments: &Value) -> Result<Prepared> {
        let properties = self.descriptor.parameters_schema["properties"]
            .as_object()
            .context("Missing parameter properties")?;
        let values = arguments
            .as_object()
            .context("Expected named script arguments")?;
        if arguments.to_string().len() > 8192 {
            bail!("Script arguments are too large");
        }
        let required = self.descriptor.parameters_schema["required"].as_array();
        for (name, value) in values {
            let expected = properties.get(name).context("Unknown script argument")?;
            if !value_type(value, expected["type"].as_str().unwrap_or_default()) {
                bail!("Unexpected value type for {name}");
            }
            if let Some(choices) = expected["enum"].as_array() {
                if !choices.contains(value) {
                    bail!("Invalid choice for {name}");
                }
            }
        }
        if required
            .into_iter()
            .flatten()
            .any(|name| !values.contains_key(name.as_str().unwrap_or_default()))
        {
            bail!("A required script argument is missing");
        }
        let code = self.descriptor.source(&self.tools_dir)?;
        let approval = self.descriptor.needs_confirm.then(|| {
            let detail = if values.is_empty() {
                None
            } else {
                serde_json::to_string_pretty(arguments).ok()
            };
            Approval {
                summary: format!(
                    "Run saved tool “{}” ({})",
                    self.descriptor.name,
                    self.descriptor.interpreter.label()
                ),
                detail,
                section: Some(Section {
                    label: format!("View {} script", self.descriptor.interpreter.label()),
                    body: code.clone(),
                    format: SectionFormat::Log,
                }),
            }
        });
        Ok(Prepared {
            operation: Operation::RunScript(PreparedScript {
                interpreter: self.descriptor.interpreter,
                code,
                arguments: arguments.clone(),
            }),
            approval,
        })
    }
}

impl SaveTool {
    pub fn validate(&self, reserved_names: &[&str]) -> Result<()> {
        crate::memory::slug(&self.name)?;
        if reserved_names.contains(&self.name.as_str()) {
            bail!("Cannot overwrite built-in tool “{}”", self.name);
        }
        short_line(&self.description, 240)?;
        validate_code(&self.code)?;
        validate_schema(&self.parameters_schema)
    }

    pub fn approval(&self) -> Approval {
        let confirm_note = if self.needs_confirm {
            "asks for confirmation on each run"
        } else {
            "runs without confirmation"
        };
        let schema_text =
            serde_json::to_string_pretty(&self.parameters_schema).unwrap_or_default();
        let body = format!(
            "# Description: {}\n# Parameters schema:\n{}\n\n# Script ({}):\n{}",
            self.description.trim(),
            schema_text,
            self.interpreter.label(),
            self.code
        );
        Approval {
            summary: format!(
                "Save custom tool “{}” ({}, {confirm_note})",
                self.name,
                self.interpreter.label()
            ),
            detail: None,
            section: Some(Section {
                label: "View script and schema".into(),
                body,
                format: SectionFormat::Log,
            }),
        }
    }

    pub fn install(self, tools_dir: &Path, reserved_names: &[&str]) -> Result<String> {
        self.validate(reserved_names)?;
        let scripts = tools_dir.join("scripts");
        fs::create_dir_all(&scripts)?;
        if !fs::symlink_metadata(&scripts)?.is_dir() {
            bail!("The scripts directory must be a real directory");
        }
        let script_name = format!("{}.{}", self.name, script_ext(self.interpreter, &self.code));
        let descriptor_path = tools_dir.join(format!("{}.toml", self.name));
        let previous_script = fs::read_to_string(&descriptor_path)
            .ok()
            .and_then(|raw| toml::from_str::<ManagedToolDescriptor>(&raw).ok())
            .map(|old| old.script);

        let descriptor = ManagedToolDescriptor {
            name: self.name.clone(),
            description: self.description.trim().to_owned(),
            parameters_schema: self.parameters_schema,
            interpreter: self.interpreter,
            script: script_name.clone(),
            needs_confirm: self.needs_confirm,
        };

        let mut source = tempfile::NamedTempFile::new_in(&scripts)?;
        source.write_all(self.code.as_bytes())?;
        source.as_file().sync_all()?;
        source.persist(scripts.join(&script_name))?;

        let mut descriptor_file = tempfile::NamedTempFile::new_in(tools_dir)?;
        descriptor_file.write_all(toml::to_string_pretty(&descriptor)?.as_bytes())?;
        descriptor_file.as_file().sync_all()?;
        descriptor_file.persist(&descriptor_path)?;

        if let Some(old_script) = previous_script {
            if old_script != script_name && !old_script.contains(['/', '\\']) {
                let _ = fs::remove_file(scripts.join(old_script));
            }
        }
        Ok(self.name)
    }
}

fn script_ext(interpreter: Interpreter, code: &str) -> &'static str {
    match interpreter {
        Interpreter::Python3 => "py",
        Interpreter::Sh => "sh",
        Interpreter::Osascript => {
            if looks_like_jxa(code) {
                "js"
            } else {
                "applescript"
            }
        }
    }
}

fn looks_like_jxa(code: &str) -> bool {
    let trimmed = code.trim_start();
    trimmed.starts_with("//")
        || trimmed.starts_with("/*")
        || code.contains("Application(")
        || code.contains("ObjC.")
}

fn read_code(path: &Path) -> Result<String> {
    let meta = fs::symlink_metadata(path)?;
    if !meta.is_file() || meta.len() > MAX_CODE_BYTES as u64 {
        bail!("Invalid saved script file");
    }
    let code = fs::read_to_string(path)?;
    validate_code(&code)?;
    Ok(code)
}

fn validate_code(code: &str) -> Result<()> {
    if code.trim().is_empty() || code.len() > MAX_CODE_BYTES || code.contains('\0') {
        bail!("Script must be nonempty text of at most 16 KiB");
    }
    Ok(())
}

fn short_line(value: &str, max: usize) -> Result<&str> {
    let value = value.trim();
    if value.is_empty() || value.len() > max || value.chars().any(char::is_control) {
        bail!("Use a short, single-line description");
    }
    Ok(value)
}

fn validate_schema(schema: &Value) -> Result<()> {
    let object = schema
        .as_object()
        .context("Use an object parameter schema")?;
    if schema["type"] != "object"
        || object
            .keys()
            .any(|key| !matches!(key.as_str(), "type" | "properties" | "required" | "additionalProperties"))
        || schema
            .get("additionalProperties")
            .is_some_and(|value| value != false)
    {
        bail!("Use an object schema with properties, required, and no additional properties");
    }
    let properties = schema["properties"]
        .as_object()
        .context("Missing parameter properties")?;
    if properties.len() > 16 {
        bail!("Use at most sixteen script parameters");
    }
    for (name, property) in properties {
        crate::memory::slug(name)?;
        let fields = property
            .as_object()
            .context("Invalid parameter definition")?;
        let kind = property["type"]
            .as_str()
            .context("Missing parameter type")?;
        if !matches!(kind, "string" | "integer" | "number" | "boolean")
            || fields
                .keys()
                .any(|field| !matches!(field.as_str(), "type" | "description" | "enum"))
        {
            bail!("Script properties support string, integer, number, boolean, and enum");
        }
        if let Some(choices) = property.get("enum") {
            if !choices
                .as_array()
                .is_some_and(|items| !items.is_empty() && items.iter().all(|item| value_type(item, kind)))
            {
                bail!("Invalid script parameter enum");
            }
        }
    }
    if let Some(required) = schema.get("required") {
        if !required.as_array().is_some_and(|fields| {
            fields
                .iter()
                .all(|field| field.as_str().is_some_and(|field| properties.contains_key(field)))
        }) {
            bail!("Required parameters must name declared properties");
        }
    }
    if schema.to_string().len() > 8000 {
        bail!("Parameter schema is too large");
    }
    Ok(())
}

fn value_type(value: &Value, kind: &str) -> bool {
    match kind {
        "string" => value.is_string(),
        "integer" => value.is_i64() || value.is_u64(),
        "number" => value.is_number(),
        "boolean" => value.is_boolean(),
        _ => false,
    }
}

#[cfg(unix)]
struct ProcessGroup(Option<nix::unistd::Pid>);

#[cfg(unix)]
impl Drop for ProcessGroup {
    fn drop(&mut self) {
        if let Some(group) = self.0 {
            let _ = nix::sys::signal::killpg(group, nix::sys::signal::Signal::SIGKILL);
        }
    }
}

async fn run_with_timeout(script: PreparedScript, deadline: Duration) -> Result<String> {
    let scratch = tempfile::tempdir()?;
    let ext = script_ext(script.interpreter, &script.code);
    let source = scratch.path().join(format!("chief.{ext}"));
    fs::write(&source, &script.code)?;

    let mut cmd = build_command(script.interpreter, &source, &script.code)?;
    cmd.env_clear()
        .env(
            "PATH",
            "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        )
        .env("TMPDIR", scratch.path())
        .env("LANG", "en_US.UTF-8")
        .env("LC_ALL", "en_US.UTF-8")
        .env("CHIEF_ARGS_JSON", script.arguments.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    if let Some(home) = dirs::home_dir() {
        cmd.env("HOME", &home).current_dir(&home);
    } else {
        cmd.env("HOME", scratch.path()).current_dir(scratch.path());
    }
    for key in ["USER", "SSL_CERT_FILE"] {
        if let Ok(val) = std::env::var(key) {
            cmd.env(key, val);
        }
    }
    #[cfg(unix)]
    cmd.process_group(0);

    let mut child = cmd.spawn().context("Could not launch script interpreter")?;
    #[cfg(unix)]
    let mut group = ProcessGroup(
        child
            .id()
            .map(|id| nix::unistd::Pid::from_raw(id as i32)),
    );
    let stdout = child.stdout.take().context("Missing script stdout pipe")?;
    let stderr = child.stderr.take().context("Missing script stderr pipe")?;
    let remaining = AtomicUsize::new(OUTPUT_LIMIT - TRUNCATED.len() - 16);

    let captured = tokio::time::timeout(deadline, async {
        tokio::try_join!(
            child.wait(),
            bounded(stdout, &remaining),
            bounded(stderr, &remaining)
        )
    })
    .await;

    let (status, (stdout, out_cut), (stderr, err_cut)) = match captured {
        Ok(result) => result?,
        Err(_) => {
            #[cfg(unix)]
            drop(group);
            let _ = child.kill().await;
            let _ = child.wait().await;
            bail!(
                "Script timed out after {}s and its process tree was terminated",
                deadline.as_secs()
            );
        }
    };
    #[cfg(unix)]
    {
        group.0 = None;
    }

    let mut output = if stdout.is_empty() {
        String::new()
    } else {
        String::from_utf8_lossy(&stdout).into_owned()
    };
    if !stderr.is_empty() {
        if !output.is_empty() && !output.ends_with('\n') {
            output.push('\n');
        }
        output.push_str("Stderr:\n");
        output.push_str(&String::from_utf8_lossy(&stderr));
    }
    if out_cut || err_cut || output.len() > OUTPUT_LIMIT {
        let mut end = output.len().min(OUTPUT_LIMIT - TRUNCATED.len());
        while !output.is_char_boundary(end) {
            end -= 1;
        }
        output.truncate(end);
        output.push_str(TRUNCATED);
    }
    if !status.success() {
        bail!("Script exited with {status}\n{output}");
    }
    Ok(if output.is_empty() {
        "Script completed".into()
    } else {
        output
    })
}

fn build_command(interpreter: Interpreter, source: &Path, code: &str) -> Result<Command> {
    let mut cmd = match interpreter {
        Interpreter::Python3 => {
            let bin = [
                "/opt/homebrew/bin/python3",
                "/usr/local/bin/python3",
                "/usr/bin/python3",
            ]
            .into_iter()
            .map(Path::new)
            .find(|path| path.is_file())
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("python3"));
            let mut c = Command::new(bin);
            c.arg("-B");
            c
        }
        Interpreter::Sh => Command::new("/bin/sh"),
        Interpreter::Osascript => {
            #[cfg(not(target_os = "macos"))]
            bail!("osascript is only available on macOS");
            #[cfg(target_os = "macos")]
            {
                let mut c = Command::new("/usr/bin/osascript");
                if looks_like_jxa(code) {
                    c.args(["-l", "JavaScript"]);
                }
                c
            }
        }
    };
    cmd.arg(source);
    Ok(cmd)
}

async fn bounded(
    mut pipe: impl AsyncRead + Unpin,
    remaining: &AtomicUsize,
) -> std::io::Result<(Vec<u8>, bool)> {
    let mut buffer = [0; 4096];
    let mut bytes = Vec::new();
    let mut cut = false;
    loop {
        let n = pipe.read(&mut buffer).await?;
        if n == 0 {
            break;
        }
        #[allow(deprecated)]
        let prior = remaining
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |value| {
                Some(value.saturating_sub(n))
            })
            .unwrap_or_default();
        let take = n.min(prior);
        bytes.extend_from_slice(&buffer[..take]);
        cut |= take < n;
    }
    Ok((bytes, cut))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shell(code: &str) -> PreparedScript {
        PreparedScript {
            interpreter: Interpreter::Sh,
            code: code.into(),
            arguments: json!({}),
        }
    }

    #[tokio::test]
    async fn times_out_process_tree_and_marks_truncated_output() {
        let error = run_with_timeout(
            shell("sleep 30 & wait"),
            Duration::from_millis(300),
        )
        .await
        .unwrap_err();
        assert!(error.to_string().contains("timed out"));

        let output = run_with_timeout(
            shell("i=0; while [ \"$i\" -lt 4000 ]; do printf 'abcdefghijklmno'; i=$((i + 1)); done"),
            Duration::from_secs(5),
        )
        .await
        .unwrap();
        assert!(output.ends_with("...truncated"));
        assert!(output.len() <= OUTPUT_LIMIT);
    }

    #[tokio::test]
    async fn cleans_up_temp_script_and_strips_api_key() {
        std::env::set_var("CHIEF_TEST_SECRET_CHECK", "should_not_leak");
        let out = run_with_timeout(
            shell("printf '%s|%s' \"$0\" \"${CHIEF_TEST_SECRET_CHECK:-clean}\""),
            Duration::from_secs(5),
        )
        .await
        .unwrap();
        let (script_path, env_val) = out.split_once('|').unwrap();
        assert_eq!(env_val, "clean");
        assert!(
            !Path::new(script_path).exists(),
            "temp script {script_path} should be deleted after run"
        );
    }

    #[test]
    fn save_tool_persists_script_and_rejects_builtins() {
        let dir = tempfile::tempdir().unwrap();
        let req = SaveTool {
            name: "word_count".into(),
            description: "Count words in text".into(),
            parameters_schema: json!({
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Text to count"}
                },
                "required": ["text"],
                "additionalProperties": false
            }),
            interpreter: Interpreter::Python3,
            code: "import json, os\nargs = json.loads(os.environ['CHIEF_ARGS_JSON'])\nprint(len(args['text'].split()))\n".into(),
            needs_confirm: false,
        };
        assert!(req.validate(&["word_count"]).is_err());
        let installed = req.install(dir.path(), &["run_script"]).unwrap();
        assert_eq!(installed, "word_count");
        assert!(dir.path().join("word_count.toml").is_file());
        assert!(dir.path().join("scripts/word_count.py").is_file());
        let loaded = ManagedTool::load_file(&dir.path().join("word_count.toml"), dir.path()).unwrap();
        assert_eq!(loaded.descriptor.name, "word_count");
        assert!(!loaded.descriptor.needs_confirm);
    }
}
