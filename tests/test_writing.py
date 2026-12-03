"""Writing response validation checks; no paid API calls."""

import json
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
import threading
import unittest
from unittest.mock import patch

import models
from models import parse_rewrites
from server import WorkspaceHandler


class WritingTests(unittest.TestCase):
    def test_main_ui_keeps_results_and_removes_static_helper_copy(self):
        root = Path(__file__).resolve().parents[1]
        html = (root / 'dist' / 'index.html').read_text(encoding='utf-8')
        app = (root / 'dist' / 'app.js').read_text(encoding='utf-8')
        for removed in (
            'Rewrites run on local Qwen', 'Image API not configured',
            'Matches memes from the full popular catalog', 'Recommendations come from Imgflip',
            'Write a post on the left first', 'Clicking “Generate image”',
        ):
            self.assertNotIn(removed, html)
        for result_id in ('sentiment', 'image-metadata', 'result-model', 'result-seed', 'result-score'):
            self.assertIn(f'id="{result_id}"', html)
        self.assertIn('.slice(0, 2)', app)
        self.assertIn('X-Generator-Model', app)

    def test_parse_requires_three_distinct_bounded_versions(self):
        self.assertEqual(parse_rewrites('prefix {"versions":["one","two","three"]}'), ['one', 'two', 'three'])
        self.assertEqual(parse_rewrites('{"versions":[{"one"},{"two"},{"three"}]}'), ['one', 'two', 'three'])
        self.assertEqual(parse_rewrites("```json\n{'versions':['one','two','three',],}\n```"), ['one', 'two', 'three'])
        self.assertEqual(parse_rewrites('["one", "two", "three"]'), ['one', 'two', 'three'])
        self.assertEqual(parse_rewrites('1. one\n2. two\n3. three'), ['one', 'two', 'three'])
        self.assertEqual(parse_rewrites('版本1：第一版\n版本2：第二版\n版本3：第三版'), ['第一版', '第二版', '第三版'])
        for versions in ([], ['a', 'a', 'b'], ['a', 1, 'b'], ['a', 'b', 'x' * 1001]):
            with self.assertRaises(ValueError):
                parse_rewrites(json.dumps({'versions': versions}))

    def test_rewrite_retry_includes_explicit_format_correction(self):
        replies = iter(('not valid', '1. first\n2. second\n3. third'))
        with patch.object(models, 'language_model', return_value=(None, None)), \
                patch.object(models, 'complete', side_effect=lambda *args, **kwargs: next(replies)) as complete:
            result = models.rewrite_post('A short post', 'concise')
        self.assertEqual(result['versions'], ['first', 'second', 'third'])
        retry_messages = complete.call_args_list[1].args[2]
        self.assertEqual(retry_messages[-2], {'role': 'assistant', 'content': 'not valid'})
        self.assertIn('Correct only the response format', retry_messages[-1]['content'])

    def test_http_writing_routes(self):
        server = ThreadingHTTPServer(('127.0.0.1', 0), WorkspaceHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        connection = HTTPConnection('127.0.0.1', server.server_port, timeout=5)
        try:
            connection.request('POST', '/api/references', json.dumps({'post': 'removed feature'}), {'Content-Type': 'application/json'})
            response = connection.getresponse()
            self.assertEqual(response.status, 404)
            response.read()
            with patch('server.rewrite_post', return_value={'versions': ['one', 'two', 'three']}) as rewrite:
                connection.request('POST', '/api/rewrite', json.dumps({'post': 'a post', 'style': 'humor'}), {'Content-Type': 'application/json'})
                response = connection.getresponse()
                self.assertEqual(response.status, 200)
                self.assertEqual(len(json.loads(response.read())['versions']), 3)
                rewrite.assert_called_once_with('a post', 'humor')
                connection.request('POST', '/api/rewrite', json.dumps({'post': 'a post', 'style': []}), {'Content-Type': 'application/json'})
                response = connection.getresponse()
                self.assertEqual(response.status, 400)
                response.read()
                self.assertEqual(rewrite.call_count, 1)
        finally:
            connection.close()
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == '__main__':
    unittest.main()
