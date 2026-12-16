"""Uniform API documentation renderer. Does not invoke or mutate API functions."""
from pathlib import Path
import inspect,json

def render_api_documentation(functions):
    document=json.loads(Path(__file__).with_name('api_contracts.json').read_text())
    expected=set(document['ordered_names'])
    if set(functions)!=expected:
        raise ValueError('API function names differ from the documented interface')
    return document['shared']+'\n\n'+'\n\n'.join(
        name+str(inspect.signature(functions[name]))+'\n'+document['functions'][name]
        for name in document['ordered_names'])
