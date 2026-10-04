"""Compact literal phrase retrieval; no linguistic acceptance decisions."""
import re


def phrase_pattern(phrases):
    trie = {}
    for phrase in phrases:
        if not isinstance(phrase, str) or not phrase:
            raise ValueError('Expected nonempty literal phrases')
        node = trie
        for char in phrase:
            node = node.setdefault(char, {})
        node[None] = True
    if not trie:
        return re.compile(r'(?!)')

    def pattern(node):
        branches = [re.escape(char) + pattern(child)
                    for char, child in node.items() if char is not None]
        body = branches[0] if len(branches) == 1 else '(?:' + '|'.join(branches) + ')'
        if not branches:
            return ''
        return '(?:' + body + ')?' if None in node else body

    # Sentence-initial capitalization must not hide a matching native phrase.
    return re.compile(r'(?<!\w)(?:' + pattern(trie) + r')(?!\w)', re.IGNORECASE)
