"""Language-owned annotation defaults; never overwrite an explicit analysis."""


def apply_feature_defaults(pos, features, rules):
    result=dict(features)
    for rule in rules:
        if pos not in rule['pos']:continue
        if any(key in result for key in rule.get('absent',[])):continue
        if any(result.get(key) not in values for key,values in rule.get('required',{}).items()):continue
        for key,value in rule['defaults'].items():result.setdefault(key,value)
    return result
