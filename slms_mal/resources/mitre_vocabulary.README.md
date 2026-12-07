# Technique vocabulary

By default, `derive_vocabulary` in `slms_mal/tools/mitre.py` builds the vocabulary from
technique names in the pinned ATT&CK STIX bundle.

To use a custom vocabulary, set `enrichment.vocabulary_file` in `config/systems.yaml` to
a tab-separated file with one `term<TAB>T1234,T1234.001` entry per line. Lines starting
with `#` are comments.
