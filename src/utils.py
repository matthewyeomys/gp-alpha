import yaml

def load_config(path = "config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)

def get_split(df, cfg, name):
    """Return the rows of df within the named split ('train', 'validation', 'test')"""
    start, end = cfg["splits"][name]
    return df.loc[start:end]

