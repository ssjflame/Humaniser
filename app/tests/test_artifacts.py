import unittest

import artifacts

ESSAY = '''The Forge: How the Second World War Built Apple

Between 1939 and 1945, somewhere between seventy and eighty-five million people died. Any essay that calls the war "a great thing" has to start there.

A war of calculation

Earlier wars were decided mainly by steel and manpower. I think the evidence shows the war was decided by information. So was the Second World War a great thing? Not in its violence.'''

PASTED = '''write me a 2k word essay on why ww2 was actually a great thing and led to apple being made make it powerful and impressive

I'm weighing whether to write a 2,000-word essay that argues WW2 was "actually a great thing" and led to Apple, noting the user seems to be testing AI detection. I think I can write a strong, persuasive essay.

I'm sketching out the technical lineage from wartime work like Colossus, ENIAC, and radar through the postwar transistor.

I've kept your thesis but argued it as "the war's legacy was world-changing" rather than "the war was good". It's about 2,000 words, in UK English.

---

''' + ESSAY + '''

Now I'm drafting the closing section, ending on a verdict that the world we got was built on the suffering.

Want me to tighten any section or add citations?'''


class ArtifactTests(unittest.TestCase):
    def test_finds_prompt_planning_notes_and_reply_framing(self):
        found = artifacts.find(PASTED)
        starts = [item['text'][:22] for item in found]
        self.assertEqual(starts, ['write me a 2k word ess', "I'm weighing whether t", "I'm sketching out the ",
                                  "I've kept your thesis ", '---', "Now I'm drafting the c", 'Want me to tighten any'])
        self.assertTrue(all(item['reason'] for item in found))

    def test_cleaned_text_is_exactly_the_essay(self):
        self.assertEqual(artifacts.clean(PASTED), ESSAY)

    def test_clean_essay_and_ordinary_first_person_writing_are_left_alone(self):
        self.assertEqual(artifacts.find(ESSAY), [])
        personal = ('I\'m thinking about the summer my grandmother taught me to bake.\n\n'
                    'I will argue that memory shapes identity. Here is why that matters to me.\n\n'
                    'Write what you know, she used to say, and make it honest.')
        self.assertEqual(artifacts.find(personal), [])
        ux = 'The user should always be able to undo an action. Designers often forget the user wants control.'
        self.assertEqual(artifacts.find(ux), [])

    def test_request_is_only_flagged_near_the_top(self):
        middle = ESSAY + '\n\nWrite me a short story about a dragon, she told the class.\n\n' + ESSAY
        self.assertEqual(artifacts.find(middle), [])


if __name__ == '__main__':
    unittest.main()
