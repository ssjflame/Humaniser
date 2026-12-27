import json
import tempfile
import time
import unittest
from datetime import date
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread
from unittest.mock import patch

import ai_detect_web as web
import similarity
import writer


class OnlineTests(unittest.TestCase):
    def test_combines_verified_matches_without_counting_a_word_twice(self):
        draft = 'The quick brown fox jumps over the lazy dog as the rain falls during the night.'
        def source(title, text):
            return {'title':title, 'url':f'https://example.org/{title}', 'site':'Example',
                    'date':'2020-10-02', 'excerpts':[text]}
        result = similarity.web_compare(draft, lambda _: [source('First','The quick brown fox jumps over the lazy dog'),
            source('Second','the lazy dog as the rain falls during the night'), source('NoMatch','Not in the draft.')])
        self.assertEqual(result['matched_words'], 16)
        self.assertEqual(len(result['sources']), 2)
        self.assertEqual(''.join(part['text'] for part in result['parts']), draft)

    def test_formats_citations_without_inventing_an_author(self):
        source = {'title':'The title','site':'Example','url':'https://example.org/title','date':''}
        got = similarity.citations(source, date(2026, 12, 27))
        self.assertEqual(set(got), {'apa','mla','chicago','harvard'})
        self.assertIn('(n.d.)', got['apa'])
        for citation in got.values():
            self.assertIn('https://example.org/title', citation)

    def test_empty_search_results_distinguished_from_provider_failure(self):
        def broken(_):
            raise OSError('Offline')
        with self.assertRaisesRegex(RuntimeError, 'unavailable'):
            similarity.web_compare('This document has enough words to run an online reference search.', broken)
        result = similarity.web_compare('This document has enough words to run an online reference search.', lambda _: [])
        self.assertEqual(result['matched_words'], 0)
        self.assertGreater(result['queries'], 0)


class ScanReuseTests(unittest.TestCase):
    def test_iterate_reuses_a_supplied_scan_instead_of_rescanning(self):
        import ai_detect_core as core
        known = {'passages': [], 'percent_unscored': 0, 'percent_flagged': 0, 'counts': {}, 'words': 0}
        calls = []
        result = core.iterate('text', lambda t: calls.append(t) or known, lambda *_: ('x', 0, []), initial=known)
        self.assertEqual(calls, [])
        self.assertIs(result['scan'], known)

    def test_rescan_job_uses_cached_scan_only_for_identical_text(self):
        jobs = web.Jobs()
        jobs.job = {}
        scan = {'passages': [], 'percent_unscored': 0, 'percent_flagged': 0, 'counts': {}, 'words': 0}
        with patch.object(web, 'scan_local', return_value=scan) as scanner:
            jobs.run('scan', 'Same text.', 'natural', 'all', '', False, None)
            self.assertEqual(scanner.call_count, 1)
            jobs.job = {}
            jobs.run('iterate', 'Same text.', 'natural', 'all', '', False, None)
            self.assertEqual(scanner.call_count, 1)
            jobs.run('iterate', 'Different text.', 'natural', 'all', '', False, None)
            self.assertEqual(scanner.call_count, 2)


class CancelTests(unittest.TestCase):
    def test_cancel_interrupts_an_ollama_request_that_is_still_waiting(self):
        import http.server, socket as socketlib
        class Hang(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_): pass
            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                self.send_response(200); self.send_header('Content-Type', 'application/x-ndjson'); self.end_headers()
                self.wfile.flush(); time.sleep(20)  # model "loading": no tokens arrive
        fake = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Hang)
        Thread(target=fake.serve_forever, daemon=True).start()
        outcome = {}
        def call():
            try:
                writer.rewrite_chunk('Some text.', 'natural')
            except BaseException as exc:
                outcome['error'] = exc
        writer.CANCEL.clear()
        with patch.object(writer, 'BASE', f'http://127.0.0.1:{fake.server_port}'):
            worker = Thread(target=call); worker.start(); time.sleep(.4)
            started = time.monotonic(); writer.cancel_active(); worker.join(5)
        writer.CANCEL.clear(); fake.shutdown()
        self.assertFalse(worker.is_alive())
        self.assertLess(time.monotonic() - started, 3)
        self.assertIsInstance(outcome.get('error'), writer.Cancelled)

    def test_cancelling_a_scan_kills_the_process_and_marks_the_job_stopped(self):
        import sys
        slow = lambda text: web.checked_process([sys.executable, '-c', 'import time; time.sleep(30)'], text, None)
        with patch.object(web, 'scan_local', slow):
            jobs = web.Jobs()
            uid = jobs.start('scan', 'Text.', 'natural', 'all', '', False, None)
            time.sleep(.5)
            self.assertTrue(jobs.cancel(uid))
            for _ in range(100):
                if jobs.lookup(uid)['state'] != 'running':
                    break
                time.sleep(.1)
        self.assertEqual(jobs.lookup(uid)['state'], 'cancelled')
        self.assertFalse(jobs.cancel('not-a-job'))
        writer.CANCEL.clear()

    def test_current_job_is_reported_so_a_refreshed_page_can_resume_it(self):
        import sys
        slow = lambda text: web.checked_process([sys.executable, '-c', 'import time; time.sleep(30)'], text, None)
        with patch.object(web, 'scan_local', slow):
            jobs = web.Jobs()
            self.assertIsNone(jobs.current())
            uid = jobs.start('scan', 'My draft.', 'casual', 'all', '', False, None)
            time.sleep(.3)
            now = jobs.current()
            self.assertEqual((now['id'], now['action'], now['style'], now['text']), (uid, 'scan', 'casual', 'My draft.'))
            self.assertIn('started', now)
            jobs.cancel(uid)
            for _ in range(100):
                if jobs.lookup(uid)['state'] != 'running':
                    break
                time.sleep(.1)
            self.assertIsNone(jobs.current())
        writer.CANCEL.clear()


class OutputTests(unittest.TestCase):
    def test_all_styles_ask_for_british_english(self):
        for style in writer.STYLES:
            self.assertIn('British English', writer.payload('A test.', style, 0)['prompt'])

    def test_optional_target_changes_the_rewrite_instruction(self):
        auto = writer.payload('An example.', 'natural', 0)
        targeted = writer.payload('An example.', 'natural', 0, target_words=75)
        self.assertNotIn('75 words', auto['prompt'])
        self.assertIn('75 words', targeted['prompt'])
        self.assertIn('Do not invent', targeted['prompt'])
        self.assertEqual(targeted['options']['num_ctx'], auto['options']['num_ctx'])

    def test_long_draft_word_budget_is_divided_across_sections(self):
        self.assertEqual(writer.allocate_words(['One two.', 'Three four five.'], 20), [8, 12])
        self.assertEqual(writer.allocate_words(['One two.', 'Three.'], None), [None, None])

    def test_save_is_opt_in_and_creates_folder_without_overwriting(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(web,'OUTPUTS',Path(tmp)/'outputs'):
            self.assertEqual(web.save_output('Example.',False), None)
            self.assertFalse(web.OUTPUTS.exists())
            first = web.save_output('A rewrite.',True)
            second = web.save_output('A second rewrite.',True)
            self.assertNotEqual(first,second)
            self.assertEqual((web.OUTPUTS/first).read_text().strip(),'A rewrite.')

    def test_web_request_requires_explicit_online_consent(self):
        with web.LocalServer(('127.0.0.1',0),web.Handler) as server:
            thread = Thread(target=server.serve_forever,daemon=True)
            thread.start()
            try:
                with patch.object(similarity,'web_compare',return_value={'sources':[], 'matched_words':0}) as called:
                    conn = HTTPConnection('127.0.0.1',server.server_port,timeout=4)
                    data={'action':'web','text':'This is a text for the web test.'}
                    headers={'Content-Type':'application/json','X-Humaniser':'local'}
                    conn.request('POST','/api/jobs',json.dumps(data),headers)
                    response=conn.getresponse()
                    self.assertEqual(response.status,400)
                    self.assertIn('consent',json.loads(response.read())['error'].lower())
                    called.assert_not_called()
                    data['online_consent']=True
                    conn.request('POST','/api/jobs',json.dumps(data),headers)
                    response=conn.getresponse()
                    self.assertEqual(response.status,202)
                    job_id=json.loads(response.read())['id']
                    for _ in range(30):
                        conn.request('GET',f'/api/jobs/{job_id}')
                        result=json.loads(conn.getresponse().read())
                        if result['state']!='running':
                            break
                        time.sleep(.01)
                    self.assertEqual(result['state'],'done')
                    self.assertIn('web',result['result'])
                    called.assert_called_once_with(data['text'])
                    conn.close()
            finally:
                server.shutdown()
                thread.join(3)
