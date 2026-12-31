"""Use Python naming conventions to refine Pygments' generic Name tokens."""

from pygments.lexers import find_lexer_class_by_name
from pygments.token import Name, Punctuation


def _name_token(word, text, end, in_parens):
    if word.isupper() and len(word) > 1:
        return Name.Constant
    if word[0].isupper() and not word.isupper():
        return Name.Class
    if text.startswith("(", end):
        return Name.Function
    if in_parens and text.startswith("=", end) and not text.startswith("==", end):
        return Name.Attribute
    return Name


def _python_lexer(base):
    class PythonLexer(base):
        def get_tokens_unprocessed(self, text, *args, **kwargs):
            tokens = super().get_tokens_unprocessed(text, *args, **kwargs)
            depth = 0
            for pos, token, word in tokens:
                if token is Punctuation:
                    depth = max(0, depth + word.count("(") - word.count(")"))
                elif token is Name:
                    token = _name_token(word, text, pos + len(word), depth > 0)
                yield pos, token, word

    return PythonLexer


def setup(app):
    for alias in ("python", "pycon", "ipython3"):
        app.add_lexer(alias, _python_lexer(find_lexer_class_by_name(alias)))
