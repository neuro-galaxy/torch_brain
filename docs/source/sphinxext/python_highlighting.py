"""Use Python naming conventions to refine Pygments' generic Name tokens."""

from pygments.lexers import find_lexer_class_by_name
from pygments.token import Keyword, Name, Punctuation


def _name_token(word, text, end, in_call):
    is_call = text.startswith("(", end)
    if word[0].isupper() and (is_call or not word.isupper()):
        return Name.Class
    if is_call:
        return Name.Function
    if in_call and text.startswith("=", end) and not text.startswith("==", end):
        return Name.Attribute
    return Name


def _python_lexer(base):
    class PythonLexer(base):
        def get_tokens_unprocessed(self, text, *args, **kwargs):
            tokens = super().get_tokens_unprocessed(text, *args, **kwargs)
            depth = 0
            in_def = False
            for pos, token, word in tokens:
                if token is Keyword and word == "def":
                    in_def = True
                elif token is Punctuation:
                    depth = max(0, depth + word.count("(") - word.count(")"))
                    if word == ")" and depth == 0:
                        in_def = False
                elif token is Name:
                    # A def's own parentheses hold parameters, not call arguments.
                    in_call = depth > (1 if in_def else 0)
                    token = _name_token(word, text, pos + len(word), in_call)
                yield pos, token, word

    return PythonLexer


def setup(app):
    for alias in ("python", "pycon", "ipython3"):
        app.add_lexer(alias, _python_lexer(find_lexer_class_by_name(alias)))
