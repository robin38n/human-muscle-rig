import json

import jsonschema
import numpy as np
import pytest

from pipeline import schemas
from pipeline.paths import ROOT

SCHEMAS = sorted((ROOT / "schema").glob("*.schema.json"))


@pytest.mark.parametrize("path", SCHEMAS, ids=lambda path: path.name)
def test_the_schemas_are_well_formed(path):
    jsonschema.Draft202012Validator.check_schema(json.loads(path.read_text(encoding="utf-8")))


@pytest.mark.parametrize("wanted", [{"type": "number"}, {"type": "integer"}, {"type": "number", "minimum": 0}])
@pytest.mark.parametrize(
    "values", [[], [1, 2], [1.5, -2], [2.0], [True], ["1"], [None, 1], [np.float64(1.5)], [[1]], (1, 2), "12", 7]
)
def test_numbers_told_apart_are_judged_as_jsonschema_judges_them(wanted, values):
    schema = {"type": "object", "properties": {"a": {"items": wanted}, "b": {"prefixItems": [{}], "items": wanted}}}
    data = {"a": values, "b": values}

    def said(validator):
        return sorted((list(e.absolute_path), e.message) for e in validator(schema).iter_errors(data))

    assert said(schemas.Validator) == said(jsonschema.Draft202012Validator)
