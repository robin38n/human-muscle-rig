from jsonschema import Draft202012Validator, exceptions, validators

PLAIN = (({"type": "number"}, {int, float}), ({"type": "integer"}, {int}))
_items = Draft202012Validator.VALIDATORS["items"]


def _numbers_at_once(validator, wanted, instance, schema):
    for alone, kinds in PLAIN:
        if wanted == alone and type(instance) is list and "prefixItems" not in schema:
            if set(map(type, instance)) <= kinds:
                return
    yield from _items(validator, wanted, instance, schema) or ()


Validator = validators.extend(Draft202012Validator, {"items": _numbers_at_once})


def first_error(validator, data):
    return exceptions.best_match(validator.iter_errors(data))
