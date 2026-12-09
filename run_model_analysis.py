from queue import Queue

import os
import sys
import ollama
import pandas as pd
import re
import json
import time
from laya import Router
from google.colab import files

import os, requests

key = ""
headers = {"Authorization": f"Bearer {key}"}

# Add project scripts to Python path
ROOT = ""
sys.path.append(ROOT)


# ---------------------------------------------------------------------------
# S1: single Noul. Scope = Alkhalil et al.'s definition: deception (social
# engineering or technical tricks) that gets the victim to take an action
# causing damage. Covers data theft and malware delivery, and malicious
# content injected into legitimate sites.
# ---------------------------------------------------------------------------


direct_questions = {
    "is_phishing": {
        "type": "noul",
        "instructions": (
            "Judging only from the evidence in the state, is this a phishing page: does it use "
            "deception, such as impersonating an organisation, service or person, or technical "
            "tricks, to get the visitor to take an action that harms them, such as handing over "
            "credentials, payment or personal data, or downloading or running malicious software, "
            "either directly or through a later step it leads to?"
        ),
        "criteria": {
            "true": (
                "The page presents itself as, or on behalf of, an organisation, service or person it "
                "does not belong to, or uses technical tricks to hide its real origin or purpose, and "
                "it asks the visitor to hand over credentials, payment or personal data, or to "
                "download, install or run something, or is a step in a flow that leads there. This "
                "includes malicious content placed on an otherwise legitimate site. Requests made "
                "through text prompts count even when no form is listed, because forms are often "
                "built by scripts. A professional look or links to the impersonated organisation's "
                "real site do not make the page legitimate."
            ),
            "false": (
                "The page's identity, titles, form targets, downloads and any data it requests are "
                "consistent with the organisation that controls the domain it is hosted on, or the "
                "page does not claim to be another organisation and neither collects sensitive data "
                "nor asks the visitor to download or run anything suspicious. Ordinary logins, shops, "
                "blogs, download sites and company pages on their own domains belong here."
            ),
        },
    },
}


choice_questions = {
    "page_verdict": {
        "type": "choice",
        "instructions": (
            "Judging only from the evidence in the state, which of the options describes this page? "
            "A phishing page uses deception, such as impersonating an organisation, service or person, "
            "or technical tricks, to get the visitor to take an action that harms them, such as handing "
            "over credentials, payment or personal data, or downloading or running malicious software, "
            "either directly or through a later step it leads to."
        ),
        "criteria": {
            "phishing": direct_questions["is_phishing"]["criteria"]["true"],
            "legitimate": direct_questions["is_phishing"]["criteria"]["false"],
            "insufficient_evidence": (
                "The state contains too little to judge the page: visible_text is empty or shows only an "
                "error, loading, parking or placeholder message, no forms or sign-in prompts are listed, "
                "and neither page_url nor the hosts indicate which organisation the page belongs to. "
                "Choose this only when neither other option can be judged. A page with little content "
                "that still asks for credentials, payment or personal data, prompts a download, or "
                "presents itself as an organisation it does not belong to is phishing, not insufficient evidence."
            ),
        },
    },
}

# ---------------------------------------------------------------------------
# S3: indicator Nouls, asked together with direct_questions["is_phishing"].
# Grouped by the part of Alkhalil et al.'s framework they operationalise.
# ---------------------------------------------------------------------------
indicator_questions = {
    "q_brand_domain_mismatch": {"type": "noul", "instructions":
        "Judging only from the state, does the page present itself as a well-known brand or "
        "organisation, in meta.title, meta.meta or as the site's own name in visible_text, whose "
        "official domain is not the registrable domain of hosts.page_host?"},
    "q_links_to_claimed_brand": {"type": "noul", "instructions":
        "Judging only from the state, do many entries in hosts.external_hosts belong to the official "
        "domain of the brand the page presents itself as, while hosts.page_host is not that domain? "
        "Ignore content-delivery, analytics, font and advertising hosts."},
    "q_urgency": {"type": "noul", "instructions":
        "Judging only from the state, does visible_text pressure the reader with urgency, threats, "
        "account suspension or a time limit?"},
    "q_reward_bait": {"type": "noul", "instructions":
        "Judging only from the state, does visible_text promise a prize, refund, gift or exclusive "
        "offer in exchange for entering data or taking an action?"},
    "q_requests_sensitive_data": {"type": "noul", "instructions":
        "Judging only from the state, does the page ask for a password, card or bank data, "
        "codes, recovery phrases or personal details, either through inputs in forms or through "
        "sign-in or entry prompts in visible_text (forms are often built by scripts and may be missing)?"},
    "q_shell_page": {"type": "noul", "instructions":
        "Judging only from the state, is the page essentially a single login, verification or "
        "data-entry step with very little other content in visible_text?"},
    "q_form_offsite": {"type": "noul", "instructions":
        "Judging only from the state, does any form submit to a host whose registrable domain is "
        "not that of hosts.page_host, or to an email address or a bare script rather than a page "
        "on the same site?"},
    "q_brand_in_url_not_domain": {"type": "noul", "instructions":
        "Judging only from the state, does page_url contain a well-known brand name, or a misspelling "
        "of one, in its subdomain, domain or path, while the registrable domain of hosts.page_host is "
        "not that brand's official domain?"},
    "q_suspicious_url_shape": {"type": "noul", "instructions":
        "Judging only from the state, does page_url have an unusual shape for a legitimate site: "
        "many hyphens, many subdomains, random-looking strings, a very long or deep path, "
        "or encoded characters?"},
    "q_ip_or_thirdparty_host": {"type": "noul", "instructions":
        "Judging only from the state, is hosts.page_host an IP address, or a third-party hosting, "
        "site-building, cloud-storage or URL-shortening service rather than a domain of the "
        "organisation's own?"},
    "q_obfuscated_scripts": {"type": "noul", "instructions":
        "Judging only from the state, do the script summaries show signs of obfuscation, such as "
        "very high character entropy, very long scripts, or use of eval, atob or similar decoding functions?"},

    "q_download_prompt": {"type": "noul", "instructions":
        "Judging only from the state, does the page prompt the visitor to download, open or install "
        "a file, browser extension, plugin or software update, or to copy and run a command?"},
}



#questions = {**direct_questions, **indicator_questions}

len_const = len(direct_questions["is_phishing"]["instructions"])# + sum(len(q["instructions"]) for q in indicator_questions.values())


# ---- Experiment mode ----
# "truncated" : iterate test.csv, read <id>.json summaries from test_json/
# "full"      : iterate test_og.csv, read index.html from test_og/<id>/
MODE = "truncated"
DATASET = "zenodo"
QUESTION_TYPE = "S3"
VALIDATION = "train"

# ---- Paths ----
if MODE == "truncated":
  if DATASET == "zenodo":
    if VALIDATION == "train":
      order_csv   = "/content/train.csv"
      data_folder = "/content/content/train_json"
    else:
      order_csv   = "/content/test.csv"
      data_folder = "/content/content/test_json"

  elif DATASET == "phreshphish":
    order_csv   = "/content/phreshphish_ds_no_html.csv"
    data_folder = "/content/content/val_data_phrehphish"
elif MODE == "full":
    order_csv   = "/content/data/test_og.csv"
    data_folder = "/content/data/content/test_og"
else:
    raise ValueError(f"unknown MODE: {MODE}")

# ---- Read order + labels ----
# test.csv / test_og.csv columns: id, label, filename  (filename only in truncated)
order_df = pd.read_csv(order_csv)


def load_site(site_id, mode, data_folder):
    """Return the prompt input string for one site.
    truncated -> the JSON summary, pretty-printed to keep its structure.
    full      -> the raw index.html text."""
    if mode == "truncated":
        json_path = os.path.join(data_folder, f"{site_id}.json")
        with open(json_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
        return json.dumps(summary, indent=2, ensure_ascii=False)
    else:  # full
        html_path = os.path.join(data_folder, str(site_id), "index.html")
        with open(html_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

#not_phish_all = pd.read_csv("/content/data/not-phishing.csv")
#phish_all = pd.read_csv("/content/data/phishing.csv")


DATAMODE = "text"

# ---- Read Models ----
# Retrieve list of available models from Ollama
#model_list = ["jev-1.14.0"]
model_list = ["clef-flash:9b"]
#model_list = ["d1:3b", "kev:9b-q8_0", "clef-flash:9b", "tev1:4b", "nimble-v3:9b", "d3:4b"]#, "d3:27b"]#, "autotrust-jev:9b", "autotrust-jev:35b"]
router = Router()  # downloads a checkpoint on first use; Router(preload=True) loads all three up front


# ---- Create JSON Dataset Loop ----
page_runs = 1  # number of runs per page for consistency checking
exception_count = 0
t5 = time.time()
for m in model_list:
    result_collection = {}  # stores results per model
    result_raw = {}         # placeholder for raw results (unused)

    if not m in result_collection.keys():
        result_collection[m] = {}

    print(m)
    print(time.time())

    pageID = 0  # unique ID per webpage

    # Iterate over dataset entries in the order given by the CSV
    for _, row in order_df.iterrows():

        if DATASET == "zenodo":
            ws_name = row["_id"]
        elif DATASET == "phreshphish":
          ws_name = row["sha256"]
        true_label = bool(row["label"])  # label comes from the CSV

        #if true_label == False and MODE == "full":
        #    ws_url = not_phish_all[not_phish_all["_id"] == ws_name]["url"].to_list()[0]
        #elif true_label == True and MODE == "full":
        #    ws_url = phish_all[phish_all["_id"] == ws_name]["url"].to_list()[0]


        # Initialize results for this page
        if not pageID in result_collection[m].keys():
            result_collection[m][pageID] = {}

        # Load the site's prompt input (JSON summary or raw HTML)
        html_summary = load_site(ws_name, MODE, data_folder)
        #html_summary = all_data[ws_name]
        #print(len(html_summary))

        # Locate corresponding folder (benign or phishing)
        if DATAMODE in ["screenshot","both", "features"]:

            if true_label == True:
                image_folder = "/content/data/content/test_og"
            else:
                image_folder = "/content/data/unpacked_folder_not_phishing"

            target_folder = os.path.join("/content/data/content/test_og", ws_name)

            # Open screenshot image (assumed .jpg in folder)
            png_file = [f for f in os.listdir(target_folder) if f.lower().endswith(".jpg")][0]
            image_path = os.path.join(target_folder, png_file)

            with open(image_path, "rb") as f:
                image_bytes = f.read()

        if QUESTION_TYPE == "S1":
          questions = direct_questions
        elif QUESTION_TYPE == "S2":
          questions = choice_questions
        elif QUESTION_TYPE == "S3":
          questions = {**direct_questions, **indicator_questions}

        # Run inference multiple times for this page
        #for i in range(page_runs):
        run_result = {}

        if m == "jev-1.14.0":
          # 2. Make a decision
          info = {
              "model": m,
              "state": html_summary,
              "questions": questions,
          }
          t1 = time.time()
          analysis_result = requests.post("https://api.typesafe.ai/v1/systemone", headers=headers, json=info)
          t2 = time.time()
          analysis_result = analysis_result.json()

        else:
          # Run model inference and time it
          try:
            try:
              t1 = time.time()
              analysis_result = ollama.systemone(
                    model=m,
                    state=html_summary,
                    questions=questions
                )
              t2 = time.time()
            except Exception as e:
                print(f"First attempt failed at iteration {pageID}: {e}")

                # Retry once
                t1 = time.time()
                analysis_result = ollama.systemone(
                    model=m,
                    state=html_summary,
                    questions=questions
                )

                t2 = time.time()

          except Exception as e:
            exception_count += 1

            print(f"Error at iteration {pageID}: {e}")

            if exception_count == 5:
                print("WARNING: Ollama has encountered 5 exceptions!")

            analysis_result = "MISSING"

        if analysis_result != "MISSING":
          res_temp = {}
          for quest, val in analysis_result["answers"].items():
            if QUESTION_TYPE == "S1":
              #S1
              res_temp[quest] = val["noul"]
            elif QUESTION_TYPE == "S2":
              #S2
              tempD = val["probabilities"]
              tempD["confidence"] = val["confidence"]
              res_temp[quest] = tempD
            elif QUESTION_TYPE == "S3":
              #S3
              res_temp[quest] = val["noul"]


          if pageID == 0:
            print(f"{m}: {res_temp}")
        else:
          res_temp = "MISSING"

        # Store results
        run_result["ws_name"] = ws_name
        run_result["True_Phish_Label"] = true_label
        run_result["runtime"] = t2 - t1
        run_result["prompt_len"] = len(html_summary) + len_const
        #run_result["analysis_result"] = analysis_result.answers["is_phishing"].noul
        #run_result["analysis_result"] = analysis_result["answers"]["is_phishing"]["noul"]

        if QUESTION_TYPE == "S2":
          run_result["analysis_result"] = res_temp["page_verdict"]
        else:
          run_result["analysis_result"] = res_temp

        result_collection[m][pageID] = run_result

        # Save intermediate results periodically
        if pageID in [100, 1000, 3000, 5000]:
            save_loc1 = f"/content/res_{m}_{pageID}_{DATASET}_{QUESTION_TYPE}_{VALIDATION}.json"
            with open(save_loc1, 'w') as fp:
                json.dump(result_collection, fp)

        pageID += 1

    # Save results for this model
    save_loc = f"/content/res_{m}_{DATASET}_{QUESTION_TYPE}_{VALIDATION}.json"
    with open(save_loc, 'w') as fp:
        json.dump(result_collection, fp)
    files.download(f"/content/res_{m}_{DATASET}_{QUESTION_TYPE}_{VALIDATION}.json")
t6 = time.time()
