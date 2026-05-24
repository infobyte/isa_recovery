# Exceptions Reference

`isatools/exceptions.py` defines the exception hierarchy for the pipeline.

## Hierarchy

```
Exception
└── ISARecoveryError
    ├── BinaryLoadError
    │   └── BinarySizeError
    ├── ObjdumpParseError
    ├── ClusteringError
    ├── AnalysisError
    │   ├── FieldCorrelationError
    │   └── EncodingValidationError
    ├── KnowledgeBaseError
    │   ├── DuplicateEntryError
    │   ├── EntryNotFoundError
    │   └── InvalidTransitionError
    ├── SLEIGHError
    │   ├── SLEIGHGenerationError
    │   └── SLEIGHValidationError
    └── AgentError
        ├── PromptLoadError
        ├── JSONParseError
        └── ToolExecutionError
```

## Exception Details

### ISARecoveryError

Base exception for all pipeline errors. All custom exceptions inherit from this.

### Parsing

| Exception          | Raised By                  | When                              |
| ------------------ | -------------------------- | --------------------------------- |
| `ObjdumpParseError`| `binary_utils.parse_objdump` | Malformed objdump output        |

### Analysis

| Exception                | Raised By                    | When                            |
| ------------------------ | ---------------------------- | ------------------------------- |
| `ClusteringError`        | `bootstrap.cluster_instructions` | Clustering algorithm failure |
| `FieldCorrelationError`  | `bit_analysis.field_correlator` | Correlation computation error |
| `EncodingValidationError`| `bit_analysis.validate_encoding` | Inconsistent field layout    |

### Knowledge Base

| Exception               | Raised By                    | When                                |
| ----------------------- | ---------------------------- | ----------------------------------- |
| `DuplicateEntryError`   | `knowledge.add_knowledge`    | Entry with same ID already exists   |
| `EntryNotFoundError`    | `knowledge.update_knowledge` | Referenced entry doesn't exist      |
| `InvalidTransitionError`| `knowledge.confirm_knowledge`| Invalid status transition           |

### SLEIGH

| Exception               | Raised By                      | When                            |
| ----------------------- | ------------------------------ | ------------------------------- |
| `SLEIGHGenerationError` | `sleigh_gen.generate_sleigh`   | Can't generate valid SLEIGH     |
| `SLEIGHValidationError` | `sleigh_gen.validate_sleigh`   | SLEIGH compiler reports errors  |

### Agent

| Exception          | Raised By                 | When                                    |
| ------------------ | ------------------------- | --------------------------------------- |
| `PromptLoadError`  | `base.load_prompt`        | Prompt template file not found          |
| `JSONParseError`   | `base.parse_json_from_response` | LLM response contains no valid JSON |
| `ToolExecutionError`| Agent tool handlers      | Tool execution fails                    |
