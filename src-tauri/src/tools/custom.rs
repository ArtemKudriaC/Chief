use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use super::code::{ManagedTool, ManagedToolDescriptor};
use super::shell::CommandLine;
use super::{schema, Approval, Operation, Prepared, Tool};

#[derive(Clone, Serialize)]
pub struct SavedToolSummary {
    pub name: String,
    pub description: String,
    pub kind: &'static str,
    pub interpreter: Option<&'static str>,
    pub needs_confirm: bool,
    pub preview: String,
}

pub enum LoadedTool {
    Command(CustomTool),
    Script(ManagedTool),
}

impl LoadedTool {
    pub fn name(&self) -> &str {
        match self {
            Self::Command(tool) => &tool.name,
            Self::Script(tool) => &tool.descriptor.name,
        }
    }

    pub fn into_boxed(self) -> Box<dyn Tool> {
        match self {
            Self::Command(tool) => Box::new(tool),
            Self::Script(tool) => Box::new(tool),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CustomTool {
    pub name: String,
    description: String,
    program: PathBuf,
    #[serde(default)]
    args: Vec<String>,
    #[serde(default)]
    parameters: BTreeMap<String, Parameter>,
    #[serde(default = "confirmation_default")]
    needs_confirm: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameter {
    description: String,
}

fn confirmation_default() -> bool {
    true
}

pub fn load(directory: &Path) -> Vec<LoadedTool> {
    let entries = match fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Vec::new(),
        Err(error) => {
            tracing::warn!(%error, "Cannot read Chief tools directory");
            return Vec::new();
        }
    };
    let mut paths: Vec<_> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "toml"))
        .collect();
    paths.sort_unstable();
    paths
        .into_iter()
        .take(64)
        .filter_map(|path| {
            let load = || -> Result<LoadedTool> {
                let metadata = fs::symlink_metadata(&path)?;
                if !metadata.is_file() || metadata.len() > 16_384 {
                    bail!("Expected a regular TOML file of at most 16 KiB");
                }
                let raw = fs::read_to_string(&path)?;
                let table: toml::Value = toml::from_str(&raw)?;
                if table.get("interpreter").is_some() {
                    return Ok(LoadedTool::Script(ManagedTool::load_file(&path, directory)?));
                }
                let tool: CustomTool = toml::from_str(&raw)?;
                tool.validate()?;
                Ok(LoadedTool::Command(tool))
            };
            match load() {
                Ok(tool) => Some(tool),
                Err(error) => {
                    tracing::warn!(path = %path.display(), %error, "Skipping invalid custom tool");
                    None
                }
            }
        })
        .collect()
}

pub fn list_summaries(directory: &Path) -> Vec<SavedToolSummary> {
    load(directory)
        .into_iter()
        .map(|tool| match tool {
            LoadedTool::Command(cmd) => {
                let line = CommandLine {
                    program: cmd.program,
                    args: cmd.args,
                };
                SavedToolSummary {
                    name: cmd.name,
                    description: cmd.description,
                    kind: "command",
                    interpreter: None,
                    needs_confirm: cmd.needs_confirm,
                    preview: line.preview(),
                }
            }
            LoadedTool::Script(managed) => {
                let preview = managed
                    .descriptor
                    .source(&managed.tools_dir)
                    .unwrap_or_else(|_| "(script file missing)".into());
                SavedToolSummary {
                    name: managed.descriptor.name,
                    description: managed.descriptor.description,
                    kind: "script",
                    interpreter: Some(managed.descriptor.interpreter.label()),
                    needs_confirm: managed.descriptor.needs_confirm,
                    preview,
                }
            }
        })
        .collect()
}

pub fn delete(directory: &Path, name: &str) -> Result<()> {
    if !identifier(name) {
        bail!("Invalid tool name");
    }
    let toml_path = directory.join(format!("{name}.toml"));
    let script_to_remove = fs::read_to_string(&toml_path)
        .ok()
        .and_then(|raw| toml::from_str::<ManagedToolDescriptor>(&raw).ok())
        .map(|desc| desc.script);
    fs::remove_file(&toml_path)?;
    if let Some(script) = script_to_remove {
        if !script.is_empty() && !script.contains(['/', '\\', '\0']) {
            let _ = fs::remove_file(directory.join("scripts").join(script));
        }
    }
    Ok(())
}

fn identifier(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 64
        && value
            .bytes()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, b'_' | b'-'))
}

fn parameter(argument: &str) -> Option<&str> {
    argument.strip_prefix('{')?.strip_suffix('}')
}

impl CustomTool {
    fn validate(&self) -> Result<()> {
        if !identifier(&self.name) || !self.program.is_absolute() {
            bail!("Custom tools need a valid name and an absolute executable path");
        }
        for arg in &self.args {
            if let Some(name) = parameter(arg) {
                if !self.parameters.contains_key(name) {
                    bail!("Undeclared custom tool argument {name}");
                }
            } else if arg.contains(['{', '}']) {
                bail!("Each placeholder must occupy its own argument");
            }
        }
        for name in self.parameters.keys() {
            if !identifier(name) || !self.args.iter().any(|arg| parameter(arg) == Some(name)) {
                bail!("Invalid or unused custom tool parameter {name}");
            }
        }
        Ok(())
    }
}

impl Tool for CustomTool {
    fn definition(&self) -> Value {
        let fields: Vec<_> = self
            .parameters
            .iter()
            .map(|(name, param)| (name.as_str(), "string", param.description.as_str()))
            .collect();
        schema(&self.name, &self.description, &fields)
    }

    fn prepare(&self, arguments: &Value) -> Result<Prepared> {
        let values = arguments
            .as_object()
            .context("Expected named command arguments")?;
        if values.len() != self.parameters.len() {
            bail!("Expected exactly the configured command arguments");
        }
        let args = self
            .args
            .iter()
            .map(|arg| {
                let Some(name) = parameter(arg) else {
                    return Ok(arg.clone());
                };
                let value = values
                    .get(name)
                    .and_then(Value::as_str)
                    .context("Expected a text argument")?;
                if value.len() > 2048 || value.trim_start().starts_with('-') || value.contains('\0')
                {
                    bail!("A custom argument cannot be an option or exceed 2048 bytes");
                }
                Ok(value.to_owned())
            })
            .collect::<Result<Vec<_>>>()?;
        let line = CommandLine {
            program: self.program.clone(),
            args,
        };
        let approval = self.needs_confirm.then(|| Approval {
            summary: format!("Run {}", self.name),
            detail: Some(line.preview()),
            section: None,
            anchor: None,
        });
        Ok(Prepared {
            operation: Operation::Command(line),
            approval,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn arguments_are_values_and_cannot_supply_extra_options() {
        let tool: CustomTool = toml::from_str(
            r#"
name = "lookup"
description = "Look up a value"
program = "/bin/echo"
args = ["{query}"]
[parameters.query]
description = "Lookup query"
"#,
        )
        .unwrap();
        tool.validate().unwrap();
        let prepared = tool
            .prepare(&json!({"query":"hello $(world); still one argument"}))
            .unwrap();
        assert!(prepared.approval.is_some());
        let Operation::Command(command) = prepared.operation else {
            panic!("expected command")
        };
        assert_eq!(command.args, ["hello $(world); still one argument"]);
        assert!(tool.prepare(&json!({"query": " --flag"})).is_err());
    }
}
