import os
from dotenv import load_dotenv
load_dotenv()
from espn_api.football import League

league = League(
    league_id=os.environ["LEAGUE_ID"], year=2026,
    espn_s2=os.environ["ESPN_S2"], swid=os.environ["ESPN_SWID"],
)

print("SCORING:")
for item in league.settings.scoring_format:
    print(f"  {item['label']}: {item['points']}")

print("ROSTER SLOTS:")
print(league.settings.position_slot_counts)