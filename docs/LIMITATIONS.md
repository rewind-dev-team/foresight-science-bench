# Scope and limitations

Each task accounts for two percentage points of full-suite Pass@1.
Runtime depends on the host. Token counts depend on the provider,
tokenizer and output budget.

## Blind evaluation

During generation, give the model only the task prompt, including its
illustrative values. Keep the evaluation ZIP, extracted files and any
reference programs outside the model's workspace and tool access.
Save the single response before running the solver. During execution,
the solver reads the input for the current study. Only the grader needs
the target arrays. Do not feed errors, scores or outputs back to the
model for a second attempt when measuring Pass@1.

## Public data and prior exposure

The public evaluation ZIP contains the answers needed for local scoring.
A model or agent with access to the archive could retrieve those answers
directly. Public prompts and data may also appear in training corpora.
Isolating the model during a run cannot rule out prior exposure.

When reporting scores, identify the dataset version, model version and
generation settings. Describe any files, tools or feedback the model
could access and disclose known training or tuning on these tasks.
Report runs with access to answers separately from blind runs.
