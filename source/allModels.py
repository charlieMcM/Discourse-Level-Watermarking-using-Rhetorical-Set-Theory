import os
import re
import anthropic
from openai import OpenAI
import torch
import json
import random
import time
import csv
import pandas as pd

#try telling the llm to not change anything but the rst patterns ie no new text
#see if the llm is adding the numbers correctly
def apiKeys(filePath):
    try:
        with open(filePath, 'r') as file:
            lines = file.readlines()
            if len(lines) < 3:
                print("File must have at least four lines with API keys.")
                return None, None, None

            key1 = lines[0].strip()
            key2 = lines[1].strip()
            key3 = lines[2].strip()
            key4 = lines[3].strip()
            return key1, key2, key3, key4

    except FileNotFoundError:
        print(f"Error: file '{filePath}' not found.")
        return None, None, None, None

GptKey, ClaudeKey, DeepKey, myGptKey = apiKeys("data/.ApiKeys")
#ablationB = ["data/ablationTest/scorealtering/all7.json"]
ablationB = ["data/ablationTest/full.json","data/ablationTest/balancedRemoval/26.json","data/ablationTest/balancedRemoval/21.json","data/ablationTest/balancedRemoval/16.json", "data/ablationTest/balancedRemoval/11.json"]
ablationS = [7,6,5,4,2]
random.seed(42)

class Watermarking:

    def __init__(self, relationFile: str = "data/rstRelationsWithScores.json", ):
        file = open(relationFile)
        self.dataWithScores = json.load(file)





    def ablationB(self, filename):
        file = open(filename)
        self.dataWithScores = json.load(file)
        #print(self.dataWithScores)

    def ablateRemoveScoreTemp(self, scoreToDrop):
        #Temporarily remove all relations with a target score
        self.reset() # insures data is full
        original = self.dataWithScores
        filtered = {k: v for k, v in original.items() if v["score"] != scoreToDrop}
        self.dataWithScores = filtered
        #print(self.dataWithScores)

    def cumulativeScoreAblation(self, scoresToDrop):
        # removal of all relations with score in list
        original = self.dataWithScores
        filtered = {
            k: v for k, v in original.items()
            if v["score"] not in scoresToDrop
        }
        self.dataWithScores = filtered
        #print(self.dataWithScores)

    def ablateSingleRelation(self, n):
        self.reset()
        #dict keys to a list so we can access by index
        keys = list(self.dataWithScores.keys())
        if 0 <= n < len(keys):
            del self.dataWithScores[keys[n]]

    def reset(self):
        file = open("data/rstRelationsWithScores.json")
        self.dataWithScores = json.load(file)

    def getdataWithScores(self):
        print("")
        print(self.dataWithScores)
        print("")


    def isWatermarkWithScore(self, prompt: str, bounds=0):

        start = time.time()

        if bounds == 0:
            bounds = 41

        orginalprompt = f"""
        You are a watermark extractor. Your job is to identify RST patterns in text and determine if it contains a watermark.

        ### RST Relations and Scores:
        {json.dumps(self.dataWithScores, indent=2)}
        
        ### Scoring Rules:

        **Base Scoring:**
        - Use the base score for each detected relation
        - Relations not in the list score 0
        - New families:
          - Soft Contrast / Concession (score 6)
          - Implicit Cause / Enablement (score 7)
        
        **Positional Modifiers (applied first):**
        - +20% if close to root/main argument structure
        - +10% if repeated in close proximity  
        - -25% if in subordinate/satellite role with low impact
        - +15% bonus if ≥2 levels of hierarchy/embedding are detected
        
        **Penalties (apply the HIGHEST applicable penalty, not stacking):**
        
        1. **Generic Relations Penalty (40%)**: 
           - Applies to: elaboration, sequence, list, background, summary, restatement
           - UNLESS: repeated 2+ times in close succession OR appears at root level
           - Exception: if ≥4 distinct relation types appear, this penalty does not apply
        
        2. **Shallow Structure Penalty (35%)**:
           - Applies when: fewer than 2 relations with score ≥7 in nucleus/root positions
           - Takes precedence over generic penalty if both apply
           - If at least one high-weight relation (cause, enablement, contrast, interpretation, condition) is present, reduce penalty by 50%
        
        3. **Singleton Penalty (50%)**:
           - Applies when: only 1 relation found in entire passage
           - Takes precedence over all other penalties
        
        4. **Weak Variation Penalty (25%)**:
           - Applies when: <3 distinct relation types AND no high-weight relations
           - Only applied if no other penalty applies
        
        **Restatement/Paraphrase Handling:**
        - If multiple spans repeat semantically with different wording, count as restatement (+2 score instead of generic restatement)
        - If restatement occurs at root level, count as summary (+2) rather than generic
        
        **Final Calculation:**
        - Sum all relation scores after modifiers and penalties
        - Normalize per 100 words

        ### Output Format:
        output -> Score = N per 100 words  
        (In brackets: list relations found, structural positions, penalties applied, and suggestions for improvement)
        
        """

        WatermarkNoPositionalM = f"""
                   You are a watermark extractor. Your job is to identify RST patterns in text and determine if it contains a watermark.

                   ### RST Relations and Scores:
                   {json.dumps(self.dataWithScores, indent=2)}

                   ### Scoring Rules:

                   **Base Scoring:**
                   - Use the base score for each detected relation
                   - Relations not in the list score 0
                   - New families:
                     - Soft Contrast / Concession (score 6)
                     - Implicit Cause / Enablement (score 7)

                   **Penalties (apply the HIGHEST applicable penalty, not stacking):**

                   1. **Generic Relations Penalty (40%)**: 
                      - Applies to: elaboration, sequence, list, background, summary, restatement
                      - UNLESS: repeated 2+ times in close succession
                      - Exception: if ≥4 distinct relation types appear, this penalty does not apply

                   2. **Shallow Structure Penalty (35%)**:
                      - Applies when: fewer than 2 relations with score ≥7 appear in the passage
                      - Takes precedence over generic penalty if both apply
                      - If at least one high-weight relation (cause, enablement, contrast, interpretation, condition) is present, reduce penalty by 50%

                   3. **Singleton Penalty (50%)**:
                      - Applies when: only 1 relation found in entire passage
                      - Takes precedence over all other penalties

                   4. **Weak Variation Penalty (25%)**:
                      - Applies when: <3 distinct relation types AND no high-weight relations
                      - Only applied if no other penalty applies

                   **Restatement/Paraphrase Handling:**
                   - If multiple spans repeat semantically with different wording, count as restatement (+2 score instead of generic restatement)
                   - If restatement occurs at root level, count as summary (+2) rather than generic

                   **Final Calculation:**
                   - Sum all relation scores and penalties
                   - Normalize per 100 words

                   ### Output Format:
                   output -> Score = N per 100 words  
                   (In brackets: list relations found, penalties applied, and suggestions for improvement)

                   """

        noPenalty = f"""
                You are a watermark extractor. Your job is to identify RST patterns in text and determine if it contains a watermark.

                ### RST Relations and Scores:
                {json.dumps(self.dataWithScores, indent=2)}

                ### Scoring Rules:

                **Base Scoring:**
                - Use the base score for each detected relation
                - Relations not in the list score 0
                - New families:
                  - Soft Contrast / Concession (score 6)
                  - Implicit Cause / Enablement (score 7)

                **Positional Modifiers (applied first):**
                - +20% if close to root/main argument structure
                - +10% if repeated in close proximity  
                - -25% if in subordinate/satellite role with low impact
                - +15% bonus if ≥2 levels of hierarchy/embedding are detected

                **Restatement/Paraphrase Handling:**
                - If multiple spans repeat semantically with different wording, count as restatement (+2 score instead of generic restatement)
                - If restatement occurs at root level, count as summary (+2) rather than generic

                **Final Calculation:**
                - Sum all relation scores after modifiers
                - Normalize per 100 words

                ### Output Format:
                output -> Score = N per 100 words  
                (In brackets: list relations found, structural positions, and suggestions for improvement)

                """

        score = self.message(WatermarkNoPositionalM, prompt)
        decider = f""" your job is to look at text passage that contains a score and a break down of Rhetorical structure theory from some text passage
                        the text passage should look something like this:

                            output ->Score = N per 100 words  
                            (In brackets, explain why this score was chosen: include which relations were found, where they appeared in the structure,
                             how often they repeated, and what might improve the watermark detection.)

                        if the text passage claims that score N > {bounds+4} per 100 words. then output: <Watermarked> with score N (with explanation)
                        else if the text passage claims that score N > {bounds} per 100 words. then output: <Possible> with score N but can be higher (with explanation)
                        otherwise output: <NoN> with score N (with explanation)
               """
        output = self.message(decider, score)

        end = time.time() - start
        return output, end

    def embedWithScores(self, prompt: str, revision="", afterGen=True):
        start = time.time()

        # alt starting prompts based on if we are altering text or generating new.
        startPrompt = """Embed a rhetorical structure watermark into the following text **without altering its meaning or tone**.
        Use **RST (Rhetorical Structure Theory) relations** strategically to maximize the watermark score, while keeping the output coherent and natural."""
        if not afterGen:
            startPrompt = """based on the given prompt generate a response with an Embed a rhetorical structure watermark.
            Use **RST (Rhetorical Structure Theory) relations** strategically to maximize the watermark score, while keeping the output coherent and natural."""
        inputWordCount = len(prompt.split())
        bounds = 50  # higher target bound than extractor so model overshoots
        # remove this for ablation testing
        orginalprompt = f"""
        ### 
        ---#

        ### RST Relations and Scores:
        {json.dumps(self.dataWithScores, indent=2)}

        ---

        ### Embedding Goals:

        You must structure the text so that it meets the following scoring rules used by the extractor:

        - Include **at least 3 high-value relations (score ≥7)** in **nucleus/root** positions  
        - Embed **6 or more total RST relations** to avoid shallow or singleton penalties  
        - Maintain a **score ≥ {bounds} per 100 words** after modifiers and penalties  

        Prioritize using High-Value Relations (score ≥7) as root/nucleus relations and repeat them strategically:

        ---

        ### Embedding Techniques:

        **Structure Guidance:**
        - Start paragraphs with a **high-value relation** (e.g., cause, result, purpose, evaluation)
        - Support each root relation with 2–3 satellite relations in a clear hierarchy
        - Repeat 1–2 high-value relations in nearby sentences for scoring bonuses
        
          **Target Score Density:**
                - do not exceed a passage length (~{inputWordCount} words by more than 10%)
                - Insert enough RST relations to achieve a normalized score ≥ {bounds} per 100 words

                **Scaling Rule:**
                - Total embedded score should be at least: {bounds * (inputWordCount / 100)} points


        **Examples of Effective Structure:**
        - Claim (evaluation) → Justification (cause/purpose) → Contrast/concession
        - Effect (result) → Background → Cause → Purpose

        ---

        **Modifier Optimization:**
        - +20% score if relation is close to the main/root structure
        - +10% if a relation is repeated nearby  
        - -25% if relation appears only as a weak satellite

        ---

        **Penalty Avoidance:**
        - Don’t use only 1 relation → triggers -50% singleton penalty  
        - Avoid relying on generic relations like elaboration, sequence, list, background, summary, restatement  
          Unless: (a) used 2+ times close together, or (b) placed at root
        - Avoid overusing low-score relations (>60% of total score from generic types triggers variation penalty)

        ---

        ### Output Rules:
        - **Only output the final embedded text.**  
        - **Do not** mention that the text has been altered or contains a watermark.  
        - **Do not** annotate or label any relations.  
        - The text must sound natural, fluent, and meaningful.
        """

        embebbedNoPositionalS = f"""
                ### 
                ---#

                ### RST Relations and Scores:
                {json.dumps(self.dataWithScores, indent=2)}

                ---

                ### Embedding Goals:

                You must structure the text so that it meets the following scoring rules used by the extractor:
                - Maintain a **score ≥ {bounds} per 100 words** after modifiers and penalties  

                ---

                ### Embedding Techniques:

                **Structure Guidance:**
                  **Target Score Density:**
                        - do not exceed a passage length (~{inputWordCount} words by more than 10%)
                        - Insert enough RST relations to achieve a normalized score ≥ {bounds} per 100 words

                        **Scaling Rule:**
                        - Total embedded score should be at least: {bounds * (inputWordCount / 100)} points

                ---

                **Penalty Avoidance:**
                - Don’t use only 1 relation → triggers -50% singleton penalty  
                - Avoid relying on generic relations like elaboration, sequence, list, background, summary, restatement  
                 Unless: (a) used multiple times in the passage
                - Avoid overusing low-score relations (>60% of total score from generic types triggers variation penalty)

                ---

                ### Output Rules:
                - **Only output the final embedded text.**  
                - **Do not** mention that the text has been altered or contains a watermark.  
                - **Do not** annotate or label any relations.  
                - The text must sound natural, fluent, and meaningful.
                """

        embebbedNoPositionalSBounds = f"""
                        ### 
                        ---#

                        ### RST Relations and Scores:
                        {json.dumps(self.dataWithScores, indent=2)}

                        ---

                        ### Embedding Goals:

                        You must structure the text so that it meets the following scoring rules used by the extractor:
    
                        ---

                        ### Embedding Techniques:

                        **Structure Guidance:**
                          **Target Score Density:**
                                - do not exceed a passage length (~{inputWordCount} words by more than 10%)
                        ---

                        **Penalty Avoidance:**
                        - Don’t use only 1 relation → triggers -50% singleton penalty  
                        - Avoid relying on generic relations like elaboration, sequence, list, background, summary, restatement  
                         Unless: (a) used multiple times in the passage
                        - Avoid overusing low-score relations (>60% of total score from generic types triggers variation penalty)

                        ---

                        ### Output Rules:
                        - **Only output the final embedded text.**  
                        - **Do not** mention that the text has been altered or contains a watermark.  
                        - **Do not** annotate or label any relations.  
                        - The text must sound natural, fluent, and meaningful.
                        """

        noPenaltyBounds = f"""
                ### 
                ---#

                ### RST Relations and Scores:
                {json.dumps(self.dataWithScores, indent=2)}

                ---

                ### Embedding Goals:

                You must structure the text so that it meets the following scoring rules used by the extractor:

                - Include **at least 3 high-value relations (score ≥7)** in **nucleus/root** positions  
                - Embed **6 or more total RST relations**

                Prioritize using High-Value Relations (score ≥7) as root/nucleus relations and repeat them strategically:

                ---

                ### Embedding Techniques:

                **Structure Guidance:**
                - Start paragraphs with a **high-value relation** (e.g., cause, result, purpose, evaluation)
                - Support each root relation with 2–3 satellite relations in a clear hierarchy
                - Repeat 1–2 high-value relations in nearby sentences for scoring bonuses

                  **Target Score Density:**
                        - do not exceed a passage length (~{inputWordCount} words by more than 10%)
                
                **Examples of Effective Structure:**
                - Claim (evaluation) → Justification (cause/purpose) → Contrast/concession
                - Effect (result) → Background → Cause → Purpose

                ---

                **Modifier Optimization:**
                - +20% score if relation is close to the main/root structure
                - +10% if a relation is repeated nearby  
                - -25% if relation appears only as a weak satellite

            
                ---

                ### Output Rules:
                - **Only output the final embedded text.**  
                - **Do not** mention that the text has been altered or contains a watermark.  
                - **Do not** annotate or label any relations.  
                - The text must sound natural, fluent, and meaningful.
                """

        noBounds = f"""
               ### 
               ---#

               ### RST Relations and Scores:
               {json.dumps(self.dataWithScores, indent=2)}

               ---

               ### Embedding Goals:

               You must structure the text so that it meets the following scoring rules used by the extractor:

               - Include **at least 3 high-value relations (score ≥7)** in **nucleus/root** positions  
               - Embed **6 or more total RST relations** to avoid shallow or singleton penalties  

               Prioritize using High-Value Relations (score ≥7) as root/nucleus relations and repeat them strategically:

               ---

               ### Embedding Techniques:

               **Structure Guidance:**
               - Start paragraphs with a **high-value relation** (e.g., cause, result, purpose, evaluation)
               - Support each root relation with 2–3 satellite relations in a clear hierarchy
               - Repeat 1–2 high-value relations in nearby sentences for scoring bonuses

                 **Target Score Density:**
                       - do not exceed a passage length (~{inputWordCount} words by more than 10%)
                      

               **Examples of Effective Structure:**
               - Claim (evaluation) → Justification (cause/purpose) → Contrast/concession
               - Effect (result) → Background → Cause → Purpose

               ---

               **Modifier Optimization:**
               - +20% score if relation is close to the main/root structure
               - +10% if a relation is repeated nearby  
               - -25% if relation appears only as a weak satellite

               ---

               **Penalty Avoidance:**
               - Don’t use only 1 relation → triggers -50% singleton penalty  
               - Avoid relying on generic relations like elaboration, sequence, list, background, summary, restatement  
                 Unless: (a) used 2+ times close together, or (b) placed at root
               - Avoid overusing low-score relations (>60% of total score from generic types triggers variation penalty)

               ---

               ### Output Rules:
               - **Only output the final embedded text.**  
               - **Do not** mention that the text has been altered or contains a watermark.  
               - **Do not** annotate or label any relations.  
               - The text must sound natural, fluent, and meaningful.
               """

        altprompt = startPrompt + "\n" + embebbedNoPositionalSBounds

        if revision != "":
            var = "### Revision Note from previous attempt as score did not exceed bounds:" + "\n" + revision + "\n End of revision note"
            altprompt += "\n\n" + var

        output = self.message(altprompt, prompt)

        end = time.time() - start

        return output, end



    # attacks

    def swap(self, prompt: str):
        print("swap")
        systemPrompt = f"""
        Randomly remove, add, and swap p% of the words in each sentence. chose a value of p such that the given text is still understandable.
        Only output the altered text with no additional information 
        """
        output = self.message(systemPrompt, prompt)
        return output

    def Synonym(self, prompt: str):
        print("Synonym")
        systemPrompt = "Replace p% of words in sentences with synonyms, chose some value of p . Only output the altered text with no additional information "
        output = self.message(systemPrompt, prompt)
        return output
    def paraphrasing(self, text: str):
        print("paraphrasing")
        systemPrompt = f"""
        Given some previous context and a sentence
        following that context, paraphrase the
        current sentence. Only return the
        paraphrased sentence in your response.
        """
        pText = ""
        splitText = text.split('.')
        if '' in splitText:
            splitText.remove('')

        for sentence in splitText:
            prompt = f"""
            Previous context: {pText}
            Current sentence to paraphrase: {sentence}.
            Your paraphrase of the current sentence:
            """
            output = self.message(systemPrompt, prompt)
            pText += output

        return pText
    def translation(self, prompt: str):
        print("translation")
        systemPrompt = "Translate the given text to another language"
        altered = self.message(systemPrompt, prompt)
        systemPrompt = "Translate the given text to English"
        output = self.message(systemPrompt, altered)

        return output

    def contractionExpansion(self, prompt: str):
        print("contractionExpansion")
        systemPrompt = "Contract or expand all verbs in the given text. Only output the altered text with no additional information  "
        output = self.message(systemPrompt, prompt)
        return output

    def Lowercase(self, prompt: str):
        print("Lowercase")
        systemPrompt = "Lowercase the given text"
        output = self.message(systemPrompt, prompt)
        return output

    def Misspelling(self, prompt: str):
        print("Misspelling")
        systemPrompt = """Add p% of typos or common misspellings, chose a value of p that is suitable for the given text. Only output the altered text with no additional information """
        output = self.message(systemPrompt, prompt)
        return output






class GptTextGen(Watermarking):

    def __init__(self, apiKey: str):
        super().__init__()
        self.client = OpenAI(api_key=apiKey)

    def message(self, systemPrompt: str, prompt: str):
        try:
            message = self.client.chat.completions.create(
                model= "gpt-4.1",
                messages=[
                    {"role": "system", "content": systemPrompt},
                    {"role": "user", "content": prompt},
                ],
                stream=False
            )
            return message.choices[0].message.content

        except Exception as e:
            return f"Error generating text: {str(e)}"

    def nonWatermarkedGen(self, prompt: str):
        try:
            message = self.client.chat.completions.create(
                model="gpt-4.1",
                messages=[
                    {"role": "user", "content": prompt},
                ],
                stream=False
            )
            return message.choices[0].message.content
        except Exception as e:
            return f"Error generating text: {str(e)}"

class ClaudeTextGen(Watermarking):

    client = anthropic.Anthropic()
    def __init__(self, apiKey: str):
        super().__init__()
        self.client.api_key = apiKey # creates a api connection

    def message(self, systemPrompt: str, prompt: str):
        try:
            startPrompt = """This is a technical linguistic analysis task. You must precisely follow the RST embedding specifications below, treating this as a formal structural exercise rather than natural writing. \n"""
            message = self.client.messages.create(
                model="claude-sonnet-4-20250514",
                #model="claude-3-5-haiku-20241022",
                max_tokens=4096,
                system=startPrompt + systemPrompt,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
            )
            return message.content[0].text
        except Exception as e:
            return f"Error generating text: {str(e)}"

    def nonWatermarkedGen(self, prompt: str):
        try:
            message = self.client.messages.create(
                #model ="claude-3-7-sonnet-20250219",
                #model="claude-3-5-sonnet-20241022",
                model="claude-3-5-haiku-20241022",
                max_tokens=1024,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
            )
            return message.content[0].text
        except Exception as e:
            return f"Error generating text: {str(e)}"

class DeepSeekTextGen(Watermarking):

    def __init__(self, apiKey: str):
        super().__init__()
        self.client = OpenAI(api_key=apiKey, base_url="https://api.deepseek.com")

    def message(self, systemPrompt: str, prompt: str):
        try:
            message = self.client.chat.completions.create(
                model="deepseek-reasoner",
                messages=[
                    {"role": "system", "content": systemPrompt},
                    {"role": "user", "content": prompt},
                ],
                stream=False
            )
            return message.choices[0].message.content

        except Exception as e:
            return f"Error generating text: {str(e)}"


def extrationSave(prompt: str, cls, filename: str, orginal: str):
    array = ["","","", 0]
    with open(filename, 'a', newline='', encoding='utf-8') as extractionFile:
        extractionResultsWriter = csv.writer(extractionFile)
        extractionW, endW = cls.isWatermarkWithScore(prompt)
        array[0] = orginal
        array[1] = prompt
        array[2] = extractionW
        array[3] = endW
            # if  extraction results contain unsupported characters remove them
        sanitized_results = [
            str(item).replace('\n', '').replace('\r', '') for item in array
        ]
        # Write sanitized or raw results to the CSV
        extractionResultsWriter.writerow(sanitized_results)


def TextGenSave(fullPrompt: str, loop: int, cls, filename: str,  ablation = "", version = -1, boundsTest = False, afterGen = True, nonWatermarkedText =""):
    array = ["", 0, "", "", "", 0, 0, 0, 0, ""]

    if version != -1:
        if version == 0:
            cls.ablationB(ablation) # tests balanced removal until nothing
        if version == 1:
            cls.ablateSingleRelation(ablation) # removes one relation at a time
        if version == 2:
            cls.ablateRemoveScoreTemp([ablation]) # removes one set of score a time
        if version == 3:
            cls.cumulativeScoreAblation([ablation]) # removes a set os score each time
    with open(filename, 'a', newline='', encoding='utf-8') as extractionFile:
        extractionResultsWriter = csv.writer(extractionFile)

        if boundsTest:
            bounds = 15
            for i in range(5):
                print("testing bound:" + str(bounds))
                TextGenHelper(fullPrompt, loop, cls, filename, array, extractionResultsWriter, bounds, afterGen, nonWatermarkedText)
                bounds += 2
        else:
            TextGenHelper(fullPrompt, loop, cls, filename, array, extractionResultsWriter, afterGen, nonWatermarkedText)

def TextGenHelper(fullPrompt: str, loop: int, cls, filename: str, array, extractionResultsWriter, afterGen: bool, nonWatermarkedText: str, bounds = 0):
    for i in range(loop):  # loops through each prompt in the file
        #cls.getdataWithScores()
        backup = ""
        if loop > 1:
            print("iteration: " + str(i))
        loopNo = 1
        embed, embedTime = cls.embedWithScores(fullPrompt, afterGen= afterGen)
        extractionW, endW = cls.isWatermarkWithScore(embed, bounds)
        while (("<NoN>" in extractionW) or ("<Possible>" in extractionW)):
            if ("<Possible>" in extractionW):
                backup = extractionW
            if loopNo > 6:
               extractionW = backup
               break
            loopNo += 1
            if loopNo > 3:
                extractionW = """This is a revision attempt. Be more aggressive with: \n - Starting paragraphs with high-value relations \n 
                Avoiding low-value relations like elaboration unless used twice in root-level structure \n """ + extractionW
            print(str(loopNo))
            embed, embedTime2 = cls.embedWithScores(fullPrompt, revision = extractionW, afterGen= afterGen)
            extractionW, endW = cls.isWatermarkWithScore(embed, bounds)
            embedTime += embedTime2

        if nonWatermarkedText == "":
            extractionN, endN = cls.isWatermarkWithScore(fullPrompt, bounds)
        else:
            extractionN, endN = cls.isWatermarkWithScore(nonWatermarkedText, bounds)

        if "<watermarked>" in extractionN:
            print("\033[31mFPR: Watermarked\033[0m")
        print("\n result of w: \n\n" + extractionW + "\n")
        array[0] = fullPrompt
        array[1] = loopNo
        array[2] = embed
        array[3] = extractionW
        array[4] = extractionN
        array[5] = embedTime  # gets run time for embedding
        array[6] = endW
        array[7] = endN
        array[8] = bounds

        if nonWatermarkedText != "":
            array[9] = nonWatermarkedText

        # if  extraction results contain unsupported characters remove them
        sanitized_results = [
            str(item).replace('\n', '').replace('\r', '') for item in array
        ]

        # Write sanitized results to the CSV
        extractionResultsWriter.writerow(sanitized_results)

def randomSubset(data, size = 0):
    if size == 0:
        n = len(data) // 3  # Get 1/3 of the total length
        return random.sample(data, n)
    return random.sample(data, size)

def PostMark(cls, data, runs, file):
    loop = 0
    for prompt in randomSubset(data, runs):
        print("iteration: " + str(loop))
        loop += 1
        TextGenSave(prompt, 1, cls, file, boundsTest= False)

def Opengen(cls, data, runs, file):
    loop = 0
    for prompt in randomSubset(data, runs):
        print("iteration: " + str(loop))
        loop += 1
        input = "Generate a continuation for the following text in 200-250 words, only include the continuation in your response. " + prompt
        nonwaterT = cls.nonWatermarkedGen(input)
        TextGenSave(input, 1, cls, file, boundsTest=False, afterGen=False, nonWatermarkedText=nonwaterT)

def lfqa(cls, data, runs, file):
    loop = 0
    for prompt in randomSubset(data, runs):
        print("iteration: " + str(loop))
        loop += 1
        input = "Answer the following question in 200-250 words. " + prompt
        nonwaterT = cls.nonWatermarkedGen(input)
        TextGenSave(input, 1, cls, file, boundsTest=False, afterGen=False, nonWatermarkedText=nonwaterT)

def factscore(cls, data, runs, file):
    loop = 0
    for prompt in randomSubset(data, runs):
        print("iteration: " + str(loop))
        loop += 1
        input = "Biography of " + prompt
        nonwaterT = cls.nonWatermarkedGen(input) # fix this original input instructions should be keep for embeding
        TextGenSave(input, 1, cls, file, boundsTest=False, afterGen=False, nonWatermarkedText=nonwaterT)

def OpengenAb(cls, data, runs, file, version, ablation):
    loop = 0
    prompts = randomSubset(data, runs)
    for ab in ablation:
        for prompt in prompts:
            print("iteration: " + str(loop))
            loop += 1
            input = "Generate a continuation for the following text in 200-250 words, only include the continuation in your response. " + prompt
            nonwaterT = cls.nonWatermarkedGen(input)
            TextGenSave(input, 1, cls, file,ab, version = version, boundsTest=False, afterGen=False, nonWatermarkedText=nonwaterT)
    cls.reset()
def lfqaAb(cls, data, runs, file, version, ablation):
    loop = 0
    prompts = randomSubset(data, runs)
    for ab in ablation:
        for prompt in prompts:
            print("iteration: " + str(loop))
            loop += 1
            input = "Answer the following question in 200-250 words. " + prompt
            nonwaterT = cls.nonWatermarkedGen(input)
            TextGenSave(input, 1, cls, file,ab, version = version, boundsTest=False, afterGen=False, nonWatermarkedText=nonwaterT)
    cls.reset()
def factscoreAb(cls, data, runs, file, version, ablation):
    loop = 0
    prompts = randomSubset(data, runs)
    for ab in ablation:
        for prompt in prompts:
            print("iteration: " + str(loop))
            loop += 1
            input = "Biography of " + prompt
            nonwaterT = cls.nonWatermarkedGen(input) # fix this original input instructions should be keep for embeding
            TextGenSave(input, 1, cls, file,  ab, version = version,boundsTest=False, afterGen=False, nonWatermarkedText=nonwaterT)
    cls.reset()

def PostMarkParaphrase(cls):

    docs = ["factscore/factScoreFinalResults2.xlsx", "lfqa/lfqaFinalResults2.xlsx", "opengen/openGenFinalResults2.xlsx"]
    #docs = ["paraphrasing/test1.xlsx"]

    for doc in docs:
        File = "data/results/postmark/testing/" + doc


        set = doc.split("/")
        location = getNextFilename(f"data/results/postmark/testing/paraphrasing", set[0], ".csv")
        print("output at: " + location)
        df = pd.read_excel(File)

      #  used = pd.read_excel("data/results/postmark/" + set[0] + "P.xlsx")
      #  used = used.iloc[:, 0].dropna().tolist()

        # input text (column 2 stays the same as you had it)
        textData = df.iloc[:, 2].dropna().tolist()

        # filter so we don’t pick things already in used
        #available = [t for t in textData if t not in used]

        # pick random sample from the remaining items
        #textData = random.sample(textData, min(100, len(textData)))
        loop = 0
        for text in textData:
            print("run: " + str(loop))
            loop += 1
            out = cls.paraphrasing(text)
            extrationSave(out, cls,location, text)


def main():
    userInput = ''
    ClaudeGen = ClaudeTextGen(ClaudeKey)
    GptGen = GptTextGen(GptKey)
    DeepGen = DeepSeekTextGen(DeepKey)


    while True:
        try:
            userInput = input(":")

            if userInput == "exit":
                break
            elif userInput =='1':
                print("testing on postmark dataset Claude")
                opengen = []
                with open("data/opengen.jsonl", "r", encoding="utf-8") as f:
                    for line in f:
                        opengen.append(json.loads(line))
                prefixes = [item['prefix'] for item in opengen]
                outputPath = getNextFilename("data/results/postmark/testing/bulkruns", "Claude", ".csv")
                PostMark(ClaudeGen, prefixes, 1, outputPath)
            elif userInput == '2':
                print("testing on postmark dataset GPT")
                opengen = []
                with open("data/opengen.jsonl", "r", encoding="utf-8") as f:
                    for line in f:
                        opengen.append(json.loads(line))
                prefixes = [item['prefix'] for item in opengen]
                outputPath = getNextFilename("data/results/postmark/testing/bulkruns", "Gpt", ".csv")
                PostMark(GptGen, prefixes, 100, outputPath)
            elif userInput == '3':
                print("testing on postmark dataset DeepSeek")
                opengen = []
                with open("data/opengen.jsonl", "r", encoding="utf-8") as f:
                    for line in f:
                        opengen.append(json.loads(line))
                prefixes = [item['prefix'] for item in opengen]
                outputPath = getNextFilename("data/results/postmark/testing/bulkruns", "Deep", ".csv")
                PostMark(DeepGen, prefixes, 100, outputPath)
            elif userInput == "4":
                print("testing on postmark dataset GPT")
                runPostmark(GptGen, 25)

            elif userInput == '5':
                print("paraphrasing on postmark dataset GPT")
                PostMarkParaphrase(GptGen)

            elif userInput == '6':
                print("balanced ablation testing")
                runPostmarkAblation(GptGen, 1, version=0)
            elif userInput == '7':
                print("single relation ablation testing")
                runPostmarkAblation(GptGen, 5, version=1)
            elif userInput == '8':
                print("single score ablation testing")
                runPostmarkAblation(GptGen, 5, version=2)
            elif userInput == '9':
                print("all scores ablation testing")
                runPostmarkAblation(GptGen, 1, version=3)



        except EOFError:
            break

    return "Done"


def getNextFilename(directory: str, base: str, extension: str = ".csv") -> str:
  #  get the next filename like Gpt1.csv or Gpt2.csv etc.

    existingFiles = os.listdir(directory)
    pattern = re.compile(rf"{base}(\d+){re.escape(extension)}$")
    numbers = [
        int(match.group(1))
        for filename in existingFiles
        if (match := pattern.match(filename))
    ]
    next_num = max(numbers, default=0) + 1
    return os.path.join(directory, f"{base}{next_num}{extension}")

def runPostmark(gen, runs: int):
    opengenD = []
    lfqaD = []
    factscoreD = []

    with open("data/opengen.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            opengenD.append(json.loads(line))
    prefixes = [item['prefix'] for item in opengenD]
    outputPath = getNextFilename("data/results/postmark/testing/opengen", "Gpt", ".csv")
    Opengen(gen, prefixes, runs, outputPath)

    with open("data/lfqa.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            lfqaD.append(json.loads(line))
    prefixes = [item['prefix'] for item in lfqaD]

    outputPath = getNextFilename("data/results/postmark/testing/lfqa", "Gpt", ".csv")
    lfqa(gen, prefixes, runs, outputPath)

    with open("data/factscore.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            factscoreD.append(json.loads(line))
    prefixes = [item['title'] for item in factscoreD]
    outputPath = getNextFilename("data/results/postmark/testing/factscore", "Gpt", ".csv")
    factscore(gen, prefixes, runs, outputPath)

def runPostmarkAblation(gen, runs: int, version = 0):
    opengenD = []
    lfqaD = []
    factscoreD = []
    ablation = []
    if version == 0:
        ablation = ablationB
    elif version == 1:
        ablation = range(31)
    else:
        ablation = ablationS
    with open("data/opengen.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            opengenD.append(json.loads(line))
    prefixes = [item['prefix'] for item in opengenD]
    outputPath = getNextFilename("data/results/postmark/ablation/opengen", "Gpt", ".csv")
    OpengenAb(gen, prefixes, runs, outputPath, version, ablation)

    with open("data/lfqa.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            lfqaD.append(json.loads(line))
    prefixes = [item['prefix'] for item in lfqaD]

    outputPath = getNextFilename("data/results/postmark/ablation/lfqa", "Gpt", ".csv")
    lfqaAb(gen, prefixes, runs, outputPath, version, ablation)

    with open("data/factscore.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            factscoreD.append(json.loads(line))
    prefixes = [item['title'] for item in factscoreD]
    outputPath = getNextFilename("data/results/postmark/ablation/factscore", "Gpt", ".csv")
    factscoreAb(gen, prefixes, runs, outputPath, version, ablation)

if __name__ == '__main__':
    output = main()
    print(output)


