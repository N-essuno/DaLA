from scripts.mine_wikipedia_spelling import isolated_changes


def diff(a,b):
    return '<table><tr><td class="diff-deletedline">'+a+'</td><td class="diff-addedline">'+b+'</td></tr></table>'


def test_reconstructs_whole_words_from_partial_html_highlighting():
    changes=list(isolated_changes(diff('a sp<del>le</del>ling example','a sp<ins>el</ins>ling example')))
    assert [(c,i) for c,i,_ in changes]==[('spelling','spleling')]


def test_does_not_treat_multiword_or_unanchored_edits_as_isolated_typos():
    assert list(isolated_changes(diff('bad','good')))==[]
    assert list(isolated_changes(diff('a bad old example','a good new example')))==[]
    assert list(isolated_changes(diff('a old example','a new extra example')))==[]
