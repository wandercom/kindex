"""Independent U1 contract: actual disposable SQLite, closed report, no authority."""
from datetime import datetime, timedelta, timezone
import hashlib
import json
from uuid import uuid4

import pytest

from kindex import query_context, retrieve
from kindex.recall_cues import source_fingerprint

AT = '2030-01-02T12:00:00Z'
QUERY = 'auroracable'

def _parse_iso(value):
    # Python 3.10 fromisoformat requires an explicit UTC offset, not Z.
    return datetime.fromisoformat(value[:-1] + '+00:00' if value.endswith('Z') else value)

@pytest.fixture(autouse=True)
def capture_clock(monkeypatch):
    # Public amendment01 explicitly directs patching only capture module clock.
    base = _parse_iso(AT)
    values = [base]
    class FixtureDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            value = values.pop(0) if len(values)>1 else values[0]
            return value.astimezone(tz) if tz is not None else value.astimezone().replace(tzinfo=None)
    try:
        from kindex import decision_utility_capture as module
    except ImportError:
        pass  # Exact old baseline has no capture implementation.
    else:
        monkeypatch.setattr(module,'datetime',FixtureDatetime)
    def set_offsets(*offsets):
        values[:] = [base+timedelta(seconds=n) for n in offsets]
    return set_offsets



def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def sha(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def add(env, node_id, weight, *, text=QUERY, project=True, trusted=True, tags=(), extra=None, status='active'):
    details = dict(extra or {})
    if project is True:
        details['project_path'] = env.project
    elif isinstance(project, str):
        details['project_path'] = project
    nid = env.rw.add_node('PRIVATE title ' + node_id, text + ' PRIVATE content',
        node_id=node_id, node_type='decision', status=status, weight=weight,
        domains=list(tags), prov_who=['fixture recorder'], prov_when='2025-01-01T00:00:00Z',
        prov_activity='fixture record', prov_source='fixture://source', extra=details,
        queue_embedding=False)
    assert nid == node_id
    if trusted:
        env.rw.verify_node(nid, verified_by='fixture reviewer', prov_method='comparison',
            verified_at='2025-01-02T00:00:00Z', valid_at='2025-01-01T00:00:00Z')
    return nid


def dataset(env):
    add(env, 'unverified-hidden', .99, trusted=False)
    add(env, 'kinbase-hidden', .98, extra={'kinbase': {'fixture': True}})
    add(env, 'foreign-hidden', .97, project=str(env.root/'other'))
    add(env, 'wrongclient-hidden', .96, tags=['client:claude'])
    add(env, 'baseline-only', .95, text='violet rain archive')
    for i in range(7):
        add(env, f'matching-{i}', .82-i*.01, tags=['client:codex'])
    add(env, 'legacy-hidden', .70, project=False)
    add(env, 'expired-hidden', .69, extra={'expires': '2029-01-01'})
    add(env, 'retired-hidden', .68, status='archived')
    return {'baseline-only', *(f'matching-{i}' for i in range(7))}


def request(env, **patch):
    from kindex.decision_utility_capture import DecisionUtilityCaptureRequest
    data = dict(graph_id=env.rw.get_meta('graph_id'), project_path=env.project,
        client_scope=query_context.TrustedClientScope(mode='client',client='codex'),
        query=QUERY, context='fixture-context', episode_id='fixture-episode', snapshot_at=AT,
        baseline_kind='full', candidate_limit=6)
    data.update(patch)
    return DecisionUtilityCaptureRequest(**data)


def capture(env, req=None):
    from kindex.decision_utility_capture import prepare_decision_utility_capture
    ro = query_context.open_query_store(env.cfg)
    try:
        return prepare_decision_utility_capture(ro, req or request(env))
    finally:
        ro.close()


def report(result, env, req):
    assert set(result) == {'mode','status','graph_id','context','episode_id','snapshot_at',
        'baseline_kind','top_k','candidate_limit','eligible_total','candidate_count','baseline_ids',
        'baseline_scope_denied','query_returned_count','query_window_omitted',
        'query_window_ceiling_reached','candidates','query_sha256','project_scope_sha256',
        'client_scope_sha256','ranking_config_sha256','recency_clock','snapshot_sha256',
        'captured_at','capture_completion_at','trusted_only','capture_format_version',
        'ranking_mode','baseline_unscored_ids','query_scored_ids','baseline_ineligible_count','query_ineligible_count','fts_degraded'}
    assert result['mode'] == 'prospective-shadow-only'
    assert result['graph_id'] == req.graph_id
    assert result['context'] == req.context and result['episode_id'] == req.episode_id
    assert result['snapshot_at'] == req.snapshot_at
    assert _parse_iso(result['captured_at']) == _parse_iso(AT)
    assert _parse_iso(result['capture_completion_at']) >= _parse_iso(result['captured_at'])
    assert result['trusted_only'] is True and result['capture_format_version']==1
    assert result['fts_degraded'] is False
    assert result['ranking_mode']=='ensemble-no-vectors-trusted-one-hop'
    assert result['baseline_ineligible_count']==0 and result['query_ineligible_count']==0
    assert result['baseline_kind'] == req.baseline_kind
    assert result['top_k'] == (5 if req.baseline_kind == 'full' else 3)
    assert result['candidate_limit'] == req.candidate_limit
    assert result['eligible_total'] is None
    assert result['candidate_count'] == len(result['candidates'])
    assert result['query_sha256'] == sha(req.query)
    assert result['project_scope_sha256'] == sha(env.project)
    assert result['client_scope_sha256'] == sha(canonical(req.client_scope.model_dump(mode='json')))
    ranking = {'ranking':env.cfg.ranking.model_dump(mode='json'),
        'attention':env.cfg.attention.model_dump(mode='json'),
        'recall_cues':env.cfg.recall_cues.model_dump(mode='json'),
        'mode':'ensemble-no-vectors-trusted-one-hop'}
    assert result['ranking_config_sha256'] == sha(canonical(ranking))
    assert result['recency_clock'] == _parse_iso(req.snapshot_at).astimezone().isoformat()
    assert result['snapshot_sha256'] == sha(canonical({k:v for k,v in result.items() if k!='snapshot_sha256'}))
    assert [c['node_id'] for c in result['candidates']] == sorted(c['node_id'] for c in result['candidates'])
    for c in result['candidates']:
        assert set(c) == {'node_id','source_sha256','baseline_rank','relevance'}
        assert 0 <= c['relevance'] <= 1
    encoded = canonical(result)
    for marker in ('PRIVATE title','PRIVATE content',QUERY,env.project,'foreign-hidden','wrongclient-hidden',
                   'unverified-hidden','kinbase-hidden','legacy-hidden','expired-hidden','retired-hidden','codex'):
        assert marker not in encoded


def test_actual_legacy_baseline_slots_no_scope_leak_or_cap_backfill(env):
    allowed = dataset(env)
    ro = query_context.open_query_store(env.cfg)
    try:
        # Actual pre-trust cap not a ranking clone: these native reads and legacy formatter
        # are independent existing behavior, not the new capture output.
        raw = ro.all_nodes(node_type='decision',status='active',limit=5)
        assert [n['id'] for n in raw] == ['unverified-hidden','kinbase-hidden','foreign-hidden','wrongclient-hidden','baseline-only']
        legacy = retrieve._trusted_context_nodes(ro,raw,trusted_only=True,evaluation_time=AT)
        assert [n['id'] for n in legacy] == ['foreign-hidden','wrongclient-hidden','baseline-only']
        matches = retrieve.hybrid_search(ro,QUERY,top_k=6,use_vectors=False,trusted_only=True,evaluation_time=AT)
        text = retrieve.format_context_block(ro,matches,query=QUERY,level='full',trusted_only=True,evaluation_time=AT)
        section = text.split('### Recent decisions',1)[1].split('###',1)[0]
        for nid in ('foreign-hidden','wrongclient-hidden','baseline-only'):
            assert 'PRIVATE title '+nid in section
        assert 'unverified-hidden' not in section and 'kinbase-hidden' not in section
        assert [n['id'] for n in retrieve.recent_decision_nodes(ro,limit=5,trusted_only=True,evaluation_time=AT)] == [n['id'] for n in legacy]
        assert [n['id'] for n in retrieve.recent_decision_nodes(ro,limit=3,trusted_only=True,evaluation_time=AT)] == ['foreign-hidden']
    finally:
        ro.close()
    before = tuple(env.rw.conn.iterdump())
    req = request(env)
    result = capture(env,req);report(result,env,req)
    assert result['baseline_ids']==['outside-scope-slot-1','outside-scope-slot-2','baseline-only']
    assert result['baseline_scope_denied']==2
    assert result['candidate_count']==6 and result['query_returned_count']==6
    assert result['query_window_ceiling_reached'] is True and result['query_window_omitted']==1
    by_id={c['node_id']:c for c in result['candidates']}
    assert set(by_id)<=allowed and by_id['baseline-only']['relevance']==0
    assert by_id['baseline-only']['baseline_rank']==1
    assert result['baseline_unscored_ids']==['baseline-only']
    assert 'baseline-only' not in result['query_scored_ids']
    for nid,c in by_id.items():
        assert c['source_sha256']==source_fingerprint(env.rw.peek_nodes([nid])[nid])
    req = request(env,baseline_kind='abridged')
    brief=capture(env,req);report(brief,env,req)
    assert brief['baseline_ids']==['outside-scope-slot-1'] and brief['baseline_scope_denied']==1
    assert tuple(env.rw.conn.iterdump())==before


def test_real_native_query_confidence_and_candidate_rank_exact_relevance_fingerprint(env):
    allowed=dataset(env);req=request(env);ro=query_context.open_query_store(env.cfg)
    try:
        clock=_parse_iso(req.snapshot_at).astimezone().replace(tzinfo=None)
        expected=retrieve.hybrid_search(ro,QUERY,top_k=6,ranking='ensemble',use_vectors=False,
            expand_graph=True,graph_hops=1,trusted_only=True,include_archived=False,
            include_expired=False,evaluation_time=req.snapshot_at,recency_time=clock,
            node_filter=lambda n:n['id'] in allowed)
        assert len(expected)==6
    finally:
        ro.close()
    result=capture(env,req);report(result,env,req)
    ids=['baseline-only']+[n['id'] for n in expected if n['id']!='baseline-only']
    ids=ids[:6]
    assert {c['node_id'] for c in result['candidates']}==set(ids)
    assert result['query_scored_ids']==[n['id'] for n in expected if n['id'] in ids]
    assert result['baseline_unscored_ids']==['baseline-only']
    native={n['id']:n['confidence'] for n in expected}
    ordered=sorted(ids,key=lambda n:(-env.rw.peek_nodes([n])[n]['weight'],n))
    for c in result['candidates']:
        assert c['relevance']==native.get(c['node_id'],0)
        assert c['baseline_rank']==ordered.index(c['node_id'])+1


def test_empty_and_scope_refusal_strict_request_writable_and_graph_identity(env):
    add(env,'foreign-hidden',.99,project=str(env.root/'other'))
    req=request(env);result=capture(env,req);report(result,env,req)
    assert result['status']=='empty' and result['candidates']==[]
    assert result['baseline_ids']==['outside-scope-slot-1'] and result['baseline_scope_denied']==1
    assert result['query_returned_count']==0 and not result['query_window_ceiling_reached']
    for patch in ({'project_path':'relative/path'},{'graph_id':'not-uuid'},{'query':''},
                  {'query':'é'*2049},{'candidate_limit':5},{'candidate_limit':129},
                  {'snapshot_at':'2030-01-02T12:00:00'},{'unexpected':True}):
        with pytest.raises(ValueError):
            request(env,**patch)
    from kindex.decision_utility_capture import prepare_decision_utility_capture
    before=tuple(env.rw.conn.iterdump())
    with pytest.raises(ValueError):
        prepare_decision_utility_capture(env.rw,req)
    ro=query_context.open_query_store(env.cfg)
    try:
        for bad in (request(env,graph_id=str(uuid4())),request(env,project_path=str(env.root/'other'))):
            with pytest.raises(ValueError):
                prepare_decision_utility_capture(ro,bad)
    finally:
        ro.close()
    assert tuple(env.rw.conn.iterdump())==before


def test_reserved_placeholder_prefix_cannot_be_real_candidate(env):
    add(env,'outside-scope-slot-1',.95)
    with pytest.raises(ValueError):
        capture(env)


def test_one_wal_read_snapshot_across_concurrent_writer(env,monkeypatch):
    add(env,'baseline-only',.95,text='violet rain archive')
    add(env,'matching-0',.80)
    previous=source_fingerprint(env.rw.peek_nodes(['matching-0'])['matching-0'])
    req=request(env)
    from kindex.store import Store
    original=Store.all_nodes
    called=[]
    def interpose(store,*args,**kwargs):
        rows=original(store,*args,**kwargs)
        if store is not env.rw and kwargs.get('node_type')=='decision' and not called:
            assert store.conn.in_transaction
            assert env.rw.conn.execute('PRAGMA journal_mode').fetchone()[0].lower()=='wal'
            env.rw.conn.execute("UPDATE nodes SET content='changed after snapshot' WHERE id='matching-0'")
            env.rw.conn.commit()
            called.append(True)
        return rows
    monkeypatch.setattr(Store,'all_nodes',interpose)
    result=capture(env,req)
    assert called
    row=next(c for c in result['candidates'] if c['node_id']=='matching-0')
    assert row['source_sha256']==previous
    assert source_fingerprint(env.rw.peek_nodes(['matching-0'])['matching-0'])!=previous


def test_prospective_clock_bounds_fresh_transaction_and_completion_before_export(env,capture_clock,monkeypatch):
    add(env,'matching-0',.90)
    from kindex.decision_utility_capture import prepare_decision_utility_capture
    req=request(env)
    capture_clock(0,2)
    result=capture(env,req);report(result,env,req)
    assert _parse_iso(result['capture_completion_at'])==_parse_iso(AT)+timedelta(seconds=2)
    from kindex.store import Store
    original=Store.all_nodes
    reads=[]
    def witness(store,*args,**kwargs):
        if kwargs.get('node_type')=='decision':
            reads.append(True)
        return original(store,*args,**kwargs)
    monkeypatch.setattr(Store,'all_nodes',witness)
    for off in (-6,6):
        capture_clock(off)
        with pytest.raises(ValueError) as e:
            capture(env,req)
        assert QUERY not in str(e.value) and not reads
    for finish in (-1,31):
        capture_clock(0,finish)
        with pytest.raises(ValueError):
            capture(env,req)
        assert reads
        reads.clear()
    capture_clock(0)
    ro=query_context.open_query_store(env.cfg)
    try:
        ro.conn.execute('BEGIN')
        with pytest.raises(ValueError):
            prepare_decision_utility_capture(ro,req)
        assert ro.conn.in_transaction and not reads
        ro.conn.rollback()
    finally:
        ro.close()


def test_relative_scope_is_denied_not_ambient_and_invalid_candidate_id_is_opaque_ineligible(env):
    add(env,'relative-hidden',.99,project='.')
    add(env,'bad id hidden',.98)
    add(env,'matching-0',.90)
    result=capture(env)
    assert result['baseline_ids']==['outside-scope-slot-1','outside-scope-slot-2','matching-0']
    assert result['baseline_scope_denied']==1 and result['baseline_ineligible_count']==1
    assert [c['node_id'] for c in result['candidates']]==['matching-0']
    assert 'relative-hidden' not in canonical(result) and 'bad id hidden' not in canonical(result)
    assert result['query_ineligible_count']>=0


def test_existing_fts_degraded_warning_is_private_only_on_opt_in_actual_disposable_store(env,capsys):
    add(env,'matching-0',.90)
    env.rw.conn.execute('DROP TABLE nodes_fts')
    env.rw.conn.commit()
    ro=query_context.open_query_store(env.cfg)
    try:
        legacy=ro.fts_search(QUERY)
        old=capsys.readouterr().err
        assert QUERY in old and 'Warning: FTS search degraded to LIKE fallback' in old
        assert any(n['id']=='matching-0' for n in legacy)
        private=ro.fts_search(QUERY,private_query_diagnostics=True)
        assert private==legacy
        assert capsys.readouterr().err.strip()=='Warning: FTS search degraded to LIKE fallback'
    finally:
        ro.close()
    result=capture(env)
    assert any(n['node_id']=='matching-0' for n in result['candidates'])
    assert result['status']=='degraded' and result['fts_degraded'] is True
    assert result['snapshot_sha256']==sha(canonical({k:v for k,v in result.items() if k!='snapshot_sha256'}))
    diagnostics=capsys.readouterr().err
    assert 'Warning: FTS search degraded to LIKE fallback' in diagnostics
    assert QUERY not in diagnostics and env.project not in diagnostics


def test_unexpected_boundary_exception_is_generic_without_private_chain(env,monkeypatch):
    from kindex.store import Store
    add(env,'matching-0',.90)
    def fault(*args,**kwargs):
        raise RuntimeError('PRIVATE QUERY '+QUERY+' '+env.project)
    monkeypatch.setattr(Store,'all_nodes',fault)
    with pytest.raises(ValueError) as info:
        capture(env)
    assert QUERY not in str(info.value) and env.project not in str(info.value)
    assert info.value.__context__ is None and info.value.__cause__ is None


def test_caller_within_skew_cannot_shift_actual_trust_admission(env,capture_clock):
    future='2030-01-02T12:00:01Z'
    add(env,'future-valid',.99,trusted=False)
    env.rw.verify_node('future-valid',verified_by='fixture reviewer',prov_method='comparison',
        verified_at=future,valid_at=future)
    add(env,'matching-0',.90)
    req=request(env,snapshot_at='2030-01-02T12:00:02Z')
    capture_clock(0)
    result=capture(env,req)
    assert _parse_iso(result['snapshot_at'])==_parse_iso(req.snapshot_at)
    assert _parse_iso(result['captured_at'])==_parse_iso(AT)
    assert result['baseline_ids']==['matching-0']
    assert {c['node_id'] for c in result['candidates']}=={'matching-0'}
    capture_clock(2)
    control=capture(env,req)
    assert 'future-valid' in control['baseline_ids']
    assert 'future-valid' in {c['node_id'] for c in control['candidates']}


@pytest.mark.parametrize('with_baseline',[False,True])
def test_empty_fallback_is_degraded_and_actual_diagnostic_passes_without_default_change(env,capsys,with_baseline):
    if with_baseline:
        add(env,'matching-0',.80)
    env.rw.conn.execute('DROP TABLE nodes_fts')
    env.rw.conn.commit()
    ro=query_context.open_query_store(env.cfg)
    try:
        marker={}
        actual=ro.fts_search('nevermatchingword',private_query_diagnostics=True,query_diagnostics=marker)
        assert actual==[] and marker=={'fts_degraded':True}
        assert capsys.readouterr().err.strip()=='Warning: FTS search degraded to LIKE fallback'
        legacy=ro.fts_search('nevermatchingword')
        assert legacy==[] and 'nevermatchingword' in capsys.readouterr().err
    finally:
        ro.close()
    result=capture(env,request(env,query='nevermatchingword'))
    assert result['query_returned_count']==0
    assert result['candidate_count']==int(with_baseline)
    # Baseline still may contribute a candidate. A failed FTS observation cannot
    # pass as a normal prepared or empty packet in either situation.
    assert result['fts_degraded'] is True and result['status']=='degraded'
    assert result['snapshot_sha256']==sha(canonical({k:v for k,v in result.items() if k!='snapshot_sha256'}))
    assert 'nevermatchingword' not in capsys.readouterr().err
