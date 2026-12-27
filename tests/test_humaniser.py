import unittest
from http.client import HTTPConnection
from threading import Thread

import ai_detect_core as scan
import ai_detect_web as web
import similarity
import writer


class WritingTests(unittest.TestCase):
    def test_presets_are_real_prompt_variants(self):
        casual = writer.payload('An example.', 'casual', 0)
        formal = writer.payload('An example.', 'formal', 0)
        self.assertNotEqual(casual['prompt'], formal['prompt'])
        self.assertIn('conversational', casual['prompt'])
        self.assertIn('formal', formal['prompt'])
        self.assertTrue(formal['prompt'].endswith('An example.\n\n### Rewritten:\n\n'))
        self.assertEqual(formal['options']['num_ctx'], 2048)
        self.assertEqual(formal['keep_alive'], 0)

    def test_review_selection_includes_weaker_agreement_and_disagreement(self):
        parts = scan.passages('Leave this.\n\n' + 'one '*30 + '\n\n' + 'two '*30)
        result = scan.summarize(parts, [None,.8,.8], [None,[.2,.8,0,0],[.8,.2,0,0]])
        rewritten, changed, _ = scan.replace_flagged(result, lambda t: (t.upper(), []), {'review','disputed'})
        self.assertEqual(changed, 2)
        self.assertIn('Leave this.', rewritten)
        self.assertIn('ONE', rewritten)
        self.assertIn('TWO', rewritten)

    def test_accepts_less_flagged_coverage_but_not_more_unscored(self):
        base = {'percent_flagged':0,'percent_review':50,'percent_disputed':50,'percent_unscored':0,
                'passages':[{'status':'review'}]}
        good = {**base,'percent_disputed':10}
        worse = {**good,'percent_disputed':0,'percent_unscored':10}
        results = iter([base,good,worse])
        result = scan.iterate('original', lambda _:next(results), lambda _, n:(str(n),1,[]),
                              targets={'review'})
        self.assertEqual(result['text'], '1')
        self.assertEqual([r['accepted'] for r in result['rounds']], [True,False])

    def test_length_and_missing_done_are_not_silently_saved(self):
        for chunks in ([b'{"response":"partial"}'],[b'{"done":true,"done_reason":"length"}']):
            with self.assertRaises(RuntimeError):
                writer.read_stream(chunks)


class SimilarityTests(unittest.TestCase):
    def test_exact_overlap_is_case_insensitive_and_keeps_full_draft(self):
        text = 'Intro 🐔. This is a short sentence copied from our source. Ending.'
        source = 'THIS IS A SHORT SENTENCE COPIED FROM OUR SOURCE, with more.'
        result = similarity.compare(text, source)
        self.assertEqual(result['matched_words'],9)
        self.assertEqual(''.join(p['text'] for p in result['parts']),text)
        self.assertEqual([p['text'] for p in result['parts'] if p['match']], ['This is a short sentence copied from our source'])

    def test_short_common_phrase_does_not_count(self):
        self.assertEqual(similarity.compare('What a fine day for a walk.', 'A fine day indeed.')['matched_words'],0)


class HttpTests(unittest.TestCase):
    def test_application_assets_and_origin_guard(self):
        with web.LocalServer(('127.0.0.1',0),web.Handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                conn = HTTPConnection('127.0.0.1',server.server_port,timeout=5)
                conn.request('GET','/')
                resp=conn.getresponse()
                self.assertEqual(resp.status,200)
                self.assertIn(b'<title>Humaniser',resp.read())
                conn.request('POST','/api/jobs','{}',{'X-Humaniser':'local','Origin':'https://example.org'})
                resp=conn.getresponse()
                self.assertEqual(resp.status,403)
                resp.read()
                conn.close()
            finally:
                server.shutdown()
                thread.join(3)
