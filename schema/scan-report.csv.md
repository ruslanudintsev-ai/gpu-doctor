# Scan CSV format

`gpu-doctor scan --csv` writes a header followed by one record per top-level
field of the [scan report](scan-report.schema.json). Columns are:

- `field`: the JSON property name, including optional fields when present.
- `value`: a JSON value. Parse this cell with a JSON decoder after reading
  the CSV. This preserves nested objects, arrays, strings, numbers, booleans
  and null without flattening keys or dropping repeated devices.

For example, an empty findings list yields `findings,[]`. Record order is
not significant. The same redaction and optional comparison settings apply
as for `--json`. Choose only one output format.
