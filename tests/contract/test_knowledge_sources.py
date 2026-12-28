"""Contrato das fontes contra o formato real do app e do motor. Dados sinteticos, montados como o app os grava."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import agent_runtime
from agent_runtime.knowledge_cli import build, call
from agent_runtime.knowledge_sources import folder_project


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def turn(turn_id, question, answer, locality="cloud", state="done", provider="claude"):
    routing = {"provider": provider, "model": "m1", "digest": None, "locality": locality} if locality else None
    return [{"role": "user", "turnId": turn_id, "text": question},
            {"role": "assistant", "turnId": turn_id, "state": state, "detail": None, "error": None, "thought": "pensei",
             "model": "m1", "usage": None, "routing": routing,
             "parts": [{"type": "text", "text": answer},
                       {"type": "tool", "name": "ler", "arguments": {}, "result": "portão da ferramenta"}]}]


def conversation(data, cid, messages, workspace=None, profile=None, share=None, at=1000):
    value = {"version": 1, "id": cid, "title": f"Conversa {cid}", "createdAt": at, "updatedAt": at, "selection": None,
             "session": None, "mode": None, "workspace": workspace, "projectProfileId": profile,
             "projectProfileName": None, "projectTaskMode": None, "draft": "portão no rascunho", "attached": [],
             "context": [], "queue": {"items": [], "paused": None}, "messages": messages}
    if share is not None:
        value["contextShare"] = share
    write(data / "conversations" / f"{cid}.json", value)


@pytest.fixture
def world(tmp_path):
    data, work, engine, other = tmp_path / "data", tmp_path / "app", tmp_path / "motor", tmp_path / "outro"
    write(data / "preferences.json", {"schemaVersion": 1, "modelPolicy": {"profile": "BALANCED"}, "projectProfiles": [
        {"id": "meu-app", "name": "App", "workspace": str(work), "taskMode": "motor", "contextIds": []}]})
    write(data / "bridge.json", {"engine": str(engine)})
    conversation(data, "c-atual", [], str(work), "meu-app")
    conversation(data, "c-velha", turn("t1", "como abre o portão?", "o portão abre com ZX81"), str(work), "meu-app")
    conversation(data, "c-outra-pasta", turn("t2", "portão?", "portão de outro projeto"), str(other), "meu-app")
    conversation(data, "c-sem-pasta", turn("t3", "portão?", "portão sem pasta"))
    host = {"dataDir": str(data), "events": str(tmp_path / "events.jsonl"), "cloudProjects": ["meu-app"]}
    return tmp_path, host, data, work, engine


def ask(host, **more):
    return call(build(host), "recall", {"conversationId": "c-atual", "projectId": "meu-app", "query": "portão",
                                        "budgetChars": 20_000, "targetLocality": "cloud", **more})


def texts(result):
    return sorted(i.text for i in result.items)


def test_reads_the_app_format_and_only_the_project_of_the_folder(world):
    _, host, *_ = world
    got = ask(host)
    assert texts(got) == ["como abre o portão?", "o portão abre com ZX81"]      # sem ferramenta, rascunho ou pensamento
    answer = next(i for i in got.items if i.record_id == "conv:c-velha:t1:a")
    assert (answer.author, answer.title, answer.at, answer.local) == ("claude:m1", "Conversa c-velha", 1000, False)


def test_a_profile_only_counts_in_its_folder_and_no_folder_is_only_itself(world):
    tmp, host, *_ = world
    assert texts(ask(host, projectId=folder_project(str(tmp / "outro")), targetLocality="local")) == [
        "portão de outro projeto", "portão?"]
    assert texts(ask(host, conversationId="c-sem-pasta", projectId=None)) == ["portão sem pasta", "portão?"]


def test_linked_folders_share_a_project(world):
    tmp, host, *_ = world
    got = ask({**host, "links": {str(tmp / "outro"): "meu-app"}})
    assert "portão de outro projeto" in texts(got)


def test_local_marks_local_only_and_running_turns(world):
    _, host, data, work, _engine = world
    conversation(data, "c-local", turn("t4", "portão local?", "portão do modelo local", "local", provider="ollama")
                 + turn("t5", "portão sem marca?", "portão sem marca", None), str(work), "meu-app")
    conversation(data, "c-so-local", turn("t6", "portão secreto?", "portão só aqui"), str(work), "meu-app",
                 share={"mode": "isolated", "localOnly": True})
    conversation(data, "c-atual", turn("t7", "portão agora?", "", state="streaming"), str(work), "meu-app")
    got = ask(host, allowLocalToCloud=True)
    assert texts(got) == ["como abre o portão?", "o portão abre com ZX81"]
    assert got.omitted == {"local": 4, "local_only": 2}
    local = texts(ask(host, targetLocality="local"))
    assert {"portão do modelo local", "portão sem marca", "portão só aqui"} <= set(local)
    assert "portão agora?" not in local


def test_the_app_local_only_profile_keeps_everything_on_the_machine(world):
    _, host, data, _work, _engine = world
    stored = json.loads((data / "preferences.json").read_text(encoding="utf-8"))
    stored["modelPolicy"] = {"profile": "LOCAL_ONLY"}
    write(data / "preferences.json", stored)
    assert (ask(host, allowLocalToCloud=True).outcome, ask(host).items) == ("local_only", ())
    assert ask(host, targetLocality="local").items
    (data / "preferences.json").write_text("{quebrado", encoding="utf-8")
    assert ask(host).outcome == "local_only"


def test_an_unknown_or_damaged_file_is_skipped_and_left_alone(world):
    _, host, data, _work, _engine = world
    folder = data / "conversations"
    (folder / "ruim.json").write_text("{", encoding="utf-8")
    write(folder / "futura.json", {"version": 2, "id": "futura", "messages": []})
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    assert ask(host).items
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before
    for path in folder.glob("c-*.json"):
        path.unlink()
    assert "conversations" in ask(host).failed_sources


def test_notes_and_runs_belong_to_the_engine_project(world):
    tmp, host, data, _, engine = world
    write(data / "plant-notes.json", {"version": 1, "notes": [
        {"room": "planta_74/suite_01", "key": "model:r1", "nickname": "Clara", "stars": 4, "reason": "boa luz",
         "by": "owner", "at": "2026-12-26T00:10:55.874Z"}]})
    catalog = tmp / "galeria" / "catalog" / "engine.jsonl"
    catalog.parent.mkdir(parents=True)
    line = {"schema": "p2s.artifact.v1", "run_id": "r1", "kind": "model", "at": "2026-12-24T20:30:52Z",
            "engineSha": "e8fa858e33", "status": "OK", "verdict": "PASS", "project": "planta_74",
            "environment": "suite_01", "type": "skp", "sha256": "0" * 64, "file": "files/x.skp"}
    catalog.write_text(json.dumps(line) + "\n" + json.dumps(line) + "\n{cortada", encoding="utf-8")
    project = folder_project(str(engine))
    full = {**host, "galleryRoot": str(tmp / "galeria"), "cloudProjects": [project]}
    got = ask(full, projectId=project, query="suíte 01 Clara")
    assert sorted(i.record_id for i in got.items) == ["note:planta_74/suite_01:model:r1", "run:model:r1"]
    assert all("files/" not in i.text for i in got.items)
    assert ask(full, query="suíte 01 Clara").items == ()
    closed = ask({**full, "cloudProjects": []}, projectId=project, query="suíte 01 Clara")
    assert closed.items == () and closed.omitted == {"no_cloud_authorization": 2}


def test_specs_come_from_the_ref_for_the_mapped_product_only(world):
    tmp, host, _data, work, _engine = world
    repo = tmp / "specs"
    (repo / "produto").mkdir(parents=True)
    (repo / "alheio").mkdir()
    (repo / "produto" / "A.md").write_text("# Spec A\nintro\n## Portão\no portão é azul\n", encoding="utf-8")
    (repo / "alheio" / "B.md").write_text("# B\nportão alheio\n", encoding="utf-8")
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}
    for args in (["init", "-q"], ["add", "."], ["commit", "-qm", "x"]):
        subprocess.run(["git", "-C", str(repo), *args], check=True, env=env)
    (repo / "produto" / "A.md").write_text("portão fora do commit\n", encoding="utf-8")
    write(tmp / "products.json", {"version": 1, "products": {"produto": [str(work)], "alheio": [str(tmp / "x")]}})
    full = {**host, "specs": {"repo": str(repo), "ref": "HEAD", "products": str(tmp / "products.json")}}
    specs = [i for i in ask(full).items if i.source == "spec"]
    assert [(i.record_id, i.title) for i in specs] == [("spec:produto/A.md#1", "Spec A · Portão")]
    assert "azul" in specs[0].text and specs[0].at > 0
    opened = call(build(full), "open", {"conversationId": "c-atual", "projectId": "meu-app", "budgetChars": 500,
                                        "targetLocality": "cloud", "recordId": "spec:produto/A.md#1"})
    assert opened.items[0].sha256 == hashlib.sha256(specs[0].text.encode()).hexdigest()


@pytest.mark.parametrize(("first", "locality"), [
    ("assunto reservado, resuma o portao", "local"),
    ("guarde esta chave " + "ghp_" + "Ab1" * 12, "cloud")])
def test_a_title_never_carries_a_local_or_secret_first_message(world, first, locality):
    _, host, data, work, _engine = world
    conversation(data, "c-titulo", turn("t8", first, "certo", locality) + turn("t9", "port\u00e3o novo?", "port\u00e3o novo"),
                 str(work), "meu-app")
    stored = data / "conversations" / "c-titulo.json"
    value = json.loads(stored.read_text(encoding="utf-8"))
    value["title"] = first[:39]
    write(stored, value)
    got = [i for i in ask(host).items if i.record_id.startswith("conv:c-titulo:t9")]
    assert got and {i.title for i in got} == {"Conversa"}


def test_a_local_only_conversation_receives_nothing_for_the_cloud_and_test_profile_is_local(world):
    _, host, data, work, _engine = world
    conversation(data, "c-atual", turn("t1", "oi", "oi"), str(work), "meu-app",
                 share={"mode": "isolated", "localOnly": True})
    assert (ask(host).outcome, ask(host).items) == ("local_only", ())
    assert ask(host, targetLocality="local").items
    conversation(data, "c-atual", [], str(work), "meu-app")
    stored = json.loads((data / "preferences.json").read_text(encoding="utf-8"))
    stored["modelPolicy"] = {"profile": "TEST"}
    write(data / "preferences.json", stored)
    assert ask(host).outcome == "local_only"


def test_an_empty_or_damaged_marked_conversation_asks_nothing_of_the_cloud(world):
    _, host, data, work, _engine = world
    conversation(data, "c-atual", [], str(work), "meu-app", share={"mode": "isolated", "localOnly": True})
    assert (ask(host).outcome, ask(host).items) == ("local_only", ())
    (data / "conversations" / "c-atual.json").write_text("{", encoding="utf-8")
    assert ask(host).outcome == "local_only"


def test_sources_are_never_written(world):
    _, host, data, *_ = world
    before = {p: p.read_bytes() for p in data.rglob("*") if p.is_file()}
    ask(host)
    assert {p: p.read_bytes() for p in data.rglob("*") if p.is_file()} == before


def test_command_line_speaks_the_contract(world):
    tmp, host, *_ = world
    write(tmp / "host.json", host)
    env = {**os.environ, "PYTHONPATH": str(Path(agent_runtime.__file__).parents[1])}

    def run(request):
        return subprocess.run([sys.executable, "-m", "agent_runtime.knowledge_cli", "recall", "--config",
                               str(tmp / "host.json")], check=False, input=json.dumps(request).encode(), capture_output=True, env=env)

    request = {"conversationId": "c-atual", "projectId": "meu-app", "query": "portão", "budgetChars": 5000,
               "targetLocality": "cloud", "allowLocalToCloud": False}
    done = run(request)
    assert done.returncode == 0 and json.loads(done.stdout)["items"][0]["recordId"].startswith("conv:c-velha")
    refused = run({**request, "cloudProjects": ["x"]})
    assert refused.returncode == 2 and json.loads(refused.stdout)["outcome"] == "unavailable"
