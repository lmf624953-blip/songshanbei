#!/usr/bin/env python3
"""Check immutable syntax reuse, bounded eviction and fresh semantic guards."""
import dataclasses
import json
from pathlib import Path

from ninetoothed.ir import IndexExpr,ssa
from ninetoothed.ir.kernel import _parse_index_expression_text
from ninetoothed.ir.module import _verify_expression


def main():
    cache=_parse_index_expression_text
    cache.cache_clear()
    first=IndexExpr.parse('x + 1')
    assert IndexExpr.parse('x + 1') is first
    try:
        first.value=7
    except dataclasses.FrozenInstanceError:
        pass
    else:
        raise AssertionError('Shared syntax tree must be immutable')
    _verify_expression(first,{'x'})
    rejected=0
    def expect_rejection(expression,declared,**kwargs):
        nonlocal rejected
        try:
            _verify_expression(expression,declared,**kwargs)
        except ssa.VerificationError:
            rejected+=1
        else:
            raise AssertionError((expression,declared,kwargs))
    expect_rejection(first,set())
    expect_rejection(first,{'x'},roles={'x':'data'})
    _verify_expression(first,{'x'},roles={'x':'extent'})
    for text in ('x / 2','x ** 9','x ** y','1.5','unknown(x)','x < 2'):
        expect_rejection(IndexExpr.parse(text),{'x','y'})
    _verify_expression(IndexExpr.parse('x < 2'),{'x'},predicate=True)
    for _ in range(2):
        try:
            IndexExpr.parse('(x +')
        except SyntaxError:
            rejected+=1
        else:
            raise AssertionError('Malformed syntax accepted')
    for index in range(700):
        IndexExpr.parse(f'x + {index}')
    info=cache.cache_info()
    assert info.maxsize==512 and info.currsize==512
    assert IndexExpr.parse('x + 1')==first
    report=dict(passed=True,invalid_calls_rejected=rejected,cache=info._asdict(),
                semantic_guards_rechecked=True,only_immutable_syntax_cached=True)
    print(json.dumps(report,indent=2))
    output=Path(__file__).resolve().parents[1]/'artifacts/index-parse-cache-check.json'
    output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
