#Imports
#nflreadpy downloads the nflverse play-by-play and participation data
#pandas is used for every table below, numpy is only needed for np.select in the weather section
import nflreadpy as nfl
import pandas as pd
import numpy as np

#wrangle_data() builds the full modeling table and saves it to data/wrangled_df_adjusted.parquet
#Steps in order: load + filter plays -> flags (division, stadium) -> drop incomplete drives ->
#personnel / formation columns -> drive-level history stats -> down & distance features ->
#situation-adjusted (bucketed) stats -> weather features -> save
def wrangle_data():
    
    #Loading Data
    #nflreadpy returns Polars DataFrames. These are the two raw sources everything below is built from.
    #pbp = play-by-play, one row per play (every snap, kickoff, punt, penalty, etc.) with hundreds of columns
    #      covering down, distance, field position, score, clock, EPA, play type, weather, and so on.
    #prt = participation, one row per play, with who was on the field: offense_personnel,
    #      defense_personnel, offense_formation, defenders_in_box. It joins to pbp on game id + play id.
    #2016 is loaded even though the models tune on 2017+, so that 2017 has a "previous season" to look back at.
    pbp = nfl.load_pbp(seasons=[2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025])
    prt = nfl.load_participation(seasons=[2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025])

    #Convert the Polars frames to pandas, since everything after this point uses pandas
    #pbp_raw / prt_raw are kept untouched (never modified below) so they can be re-read later,
    #e.g. the weather section pulls roof + temp back out of pbp_raw
    pbp_raw = pbp.to_pandas()
    prt_raw = prt.to_pandas()

    #Cache the raw data as parquet so it does not have to be re-downloaded every time
    pbp_raw.to_parquet('data/pbp_raw.parquet', index=False)
    prt_raw.to_parquet('data/prt_raw.parquet', index=False)

    #Renaming the id columns so they match across both tables and are not confused with other id columns
    #(nflverse_play_id = the play's number inside a game, nflverse_game_id = e.g. 2025_01_DAL_PHI)
    pbp = pbp_raw.copy().rename(columns = {"play_id": "nflverse_play_id", "game_id": "nflverse_game_id"})

    #Only the play-by-play columns the project actually uses (the raw table has hundreds)
    #Grouped roughly as: ids / game context, situation (down, distance, field position, clock, score),
    #outcome (yards, EPA, success, turnover flags), drive info, and environment (roof, surface, weather)
    PBP_COLUMNS = [
        "nflverse_play_id", "nflverse_game_id", "week", "home_team", "posteam", "defteam", "yardline_100","qtr", 'game_half',
        "drive", "fixed_drive", "down", "ydstogo", "play_type", "yards_gained", "penalty", "qb_scramble",
        "sack", "fumble_lost", "interception", "third_down_failed", "fourth_down_failed", "epa", "success",
        "fixed_drive_result", "posteam_score", "posteam_score_post", "touchdown",
        "score_differential", "half_seconds_remaining", "game_seconds_remaining", "wp",
        'posteam_timeouts_remaining', 'defteam_timeouts_remaining', 'shotgun', 'no_huddle', 'goal_to_go',
        "two_point_attempt", 'div_game', 'weather', 'wind', 'roof', 'location', 'surface'
    ]

    #Same id rename for the participation table so the two can be merged later
    prt = prt_raw.copy().rename(columns = {"play_id": "nflverse_play_id"})

    #Participation columns that are kept: the two ids to join on, the formation, and who was on the field
    PRT_COLUMNS = ['nflverse_game_id', 'nflverse_play_id', 'offense_personnel', 'offense_formation',
                'defenders_in_box', 'defense_personnel']

    #Subsetting both tables down to the columns listed above
    pbp = pbp[PBP_COLUMNS]
    prt = prt[PRT_COLUMNS]


    #Boolean mask of the plays the model cares about: designed runs and passes with no penalty
    #(penalty plays are dropped because the play type that actually "counted" is murky)
    #Kickoffs, punts, field goals, kneels, spikes, etc. are excluded by the play_type filter
    offensive_plays = (
        pbp["play_type"].isin(["run", "pass"])
        & (pbp["penalty"] == 0)
    )


    #df = the main modeling table. One row per offensive run/pass play, which every later step adds columns to
    df = pbp[offensive_plays].copy()

    #Season / year / week come from the game id string (e.g. '2025_01_DAL_PHI' -> 2025 and week 1)
    #season and year are identical copies, kept because different parts of the project use each name
    df["season"] = df["nflverse_game_id"].str[:4].astype(int)
    df['year'] = df['nflverse_game_id'].str[:4].astype(int)
    df['week'] = df['nflverse_game_id'].str.split('_').str[1].astype(int)

    #Half as a number: 1st half = 1, 2nd half = 2, overtime = 3
    df['half'] = df['game_half'].map({'Half1' : 1, 'Half2' : 2, 'Overtime' : 3})


    #Attaching the participation data (personnel + formation) to each play
    #Inner join: plays with no participation record are dropped, so df only keeps plays with personnel info
    df = pd.merge(df, prt, how = "inner", on = ["nflverse_play_id", "nflverse_game_id"])

    #Plays missing personnel info are not dropped here. The drive-level missing-value filter further down
    #checks every column except the weather ones (which includes offense_personnel and defense_personnel)
    #and removes the whole drive instead, which keeps the drive-level stats built from complete drives

    #Is it s a 2 point play?
    #down becomes 1-4 for normal plays, 5 for a two-point conversion attempt (which has no down in the raw data),
    #and 0 for anything else, which is then thrown out
    def two_point_adjustment(row):
        if row['down'] in range (1,5):
            return row['down']
        elif row['two_point_attempt'] == 1:
            return 5
        else:
            return 0

    df['down'] = df.apply(two_point_adjustment, axis = 1)
    df = df[df['down'] > 0]

    #Divisions
    #Used to flag division games (teams that play each other twice a year, so scouting familiarity is higher)
    divisions = {
        'AFC_N' : ['BAL', 'CIN', 'PIT', 'CLE'],
        'AFC_E' : ['BUF', 'NYJ', 'MIA', 'NE'],
        'AFC_W' : ['DEN', 'KC', 'LAC', 'LV'],
        'AFC_S' : ['HOU', 'IND', 'JAX', 'TEN'],
        'NFC_N' : ['DET', 'MIN', 'GB', 'CHI'],
        'NFC_E' : ['PHI', 'DAL', 'NYG', 'WAS'],
        'NFC_W' : ['SF', 'LAR', 'SEA', 'ARI'],
        'NFC_S' : ['CAR', 'TB', 'ATL', 'NO']
    }

    #Conferences
    conferences = {
        'AFC' : ['BAL', 'CIN', 'PIT', 'CLE', 'BUF', 'NYJ', 'MIA', 'NE', 'DEN', 'KC', 'LAC', 'LV', 'HOU', 'IND', 'JAX', 'TEN'],
        'NFC' : ['DET', 'MIN', 'GB', 'CHI', 'PHI', 'DAL', 'NYG', 'WAS', 'SF', 'LAR', 'SEA', 'ARI', 'CAR', 'TB', 'ATL', 'NO']
    }

    #Relating backwards with divisions and conferences
    #Flips each dictionary so a team abbreviation looks up its own division / conference
    team_to_div = {team: div for div, teams in divisions.items() for team in teams}
    team_to_conf = {team: conf for conf, teams in conferences.items() for team in teams}

    #Division and conference of the offense (posteam) and defense (defteam) on every play
    df['posteam_div'] = df['posteam'].map(team_to_div)
    df['defteam_div'] = df['defteam'].map(team_to_div)
    df['posteam_conf'] = df['posteam'].map(team_to_conf)
    df['defteam_conf'] = df['defteam'].map(team_to_conf)

    #Corresponding flags
    #division_game = 1 when both teams are in the same division
    #out_of_conference_game = 1 when the two teams are in different conferences
    df['division_game'] = (df['posteam_div'] == df['defteam_div']).astype(int)
    df['out_of_conference_game'] = (df['posteam_conf'] != df['defteam_conf']).astype(int)

    #Stadium and surface flags
    #Strip stray whitespace from the surface text before comparing it
    df['surface'] = df['surface'].str.strip()

    #Roof flags: is_dome = closed roof / dome, is_outdoors = open roof / outdoors
    df['is_dome'] = ((df['roof'] == 'closed') | (df['roof'] == 'dome')).astype(int)
    df['is_outdoors'] = ((df['roof'] == 'open') | (df['roof'] == 'outdoors')).astype(int)

    #is_indoors = closed roof / dome, the opposite of is_outdoors (same condition as is_dome)
    df['is_indoors'] = ((df['roof'] == 'closed') | (df['roof'] == 'dome')).astype(int)

    #Surface flags: any turf variant (fieldturf, astroturf, etc.) vs plain grass
    df['is_turf'] = ((df['surface'].str.contains('turf'))).astype(int)

    #Neutral site games (e.g. international games) and whether the offense is the home team
    df['is_neutral'] = (df['location'] == 'Neutral').astype(int)
    df['is_grass'] = (df['surface'] == 'grass').astype(int)
    df['is_home_team'] = (df['posteam'] == df['home_team']).astype(int)

    #Flag plays with at least one missing value
    #A drive is a unit of play-calling, so if one play in a drive has missing data the whole drive is removed below
    #(grouping keys: game + offense + drive number)
    group_cols = ['nflverse_game_id', 'posteam', 'fixed_drive']

    #Weather columns are allowed to be missing (indoor games have none), so they are excluded from the check
    cols = ["weather", "wind", "temp"]

    #has_missing = a boolean Series aligned with df: True when any non-weather column is NaN on that play
    has_missing = df.drop(
        columns=cols, errors="ignore"
    ).isna().any(axis=1)

    #Flag entire drives that contain at least one incomplete play
    #transform('any') spreads True to every play in a drive if any play in that drive is True
    bad_drives = (
        has_missing
        .groupby([df[col] for col in group_cols], dropna=False)
        .transform('any')
    )
    #Keep only drives with no missing values
    df = df.loc[~bad_drives].copy()

    #Personnel counts
    #Offense and defense personnel come as text like "1 RB, 1 TE, 3 WR" or "4 DL, 2 LB, 5 DB"
    #These become one numeric column per position, e.g. num_off_WR = 3
    OFFENSE_POSITIONS = [
            'RB', 'TE', 'WR', 'QB', 'G', 'C', 'T', 'FB'
    ]

    DEFENSE_POSITIONS = [
        'DE', 'DL', 'MLB', 'ILB', 'LB', 'OLB', 'DB', 'FS', 'SS', "ILB", "NT"
    ]

    #Reads one personnel string and returns how many players of position_t were on the field
    #Returns 0 if the position is not listed or the personnel value is missing
    def get_targeted_personnel(position_t, row, personnel_col):
        value = row[personnel_col]

        if not isinstance(value, str):
            return 0

        for position_group in value.split(","):
            parts = position_group.strip().split()

            if len(parts) >= 2 and parts[1] == position_t:
                return int(parts[0])

        return 0

    #Adds num_off_<position> columns from offense_personnel
    for position in OFFENSE_POSITIONS:
        df[f"num_off_{position}"] = df.apply(
            lambda row: get_targeted_personnel(
                position, row, "offense_personnel"
            ),
            axis=1
        )

    #Adds num_def_<position> columns from defense_personnel
    for position in DEFENSE_POSITIONS:
        df[f"num_def_{position}"] = df.apply(
            lambda row: get_targeted_personnel(
                position, row, "defense_personnel"
            ),
            axis=1
        )

    #FORMATIONS
    #One-hot encode the offensive formation (SHOTGUN, I_FORM, EMPTY, ...) into formation_<name> 0/1 columns
    formation_dummies = pd.get_dummies(df['offense_formation'], prefix="formation")
    df = pd.concat([df, formation_dummies], axis=1)

    #Safety net: drop any play that still has no down or distance
    df = df.dropna(subset=["down", "ydstogo"]).copy()

    #Run vs pass splits
    #EPA / success only filled in for the matching play type (NaN otherwise) so that
    #averaging them later gives "EPA per run play" and "EPA per pass play" separately
    df['run_epa'] = df['epa'].where(df['play_type'] == 'run')
    df['pass_epa'] = df['epa'].where(df['play_type'] == 'pass')
    df['run_success'] = df['success'].where(df['play_type'] == 'run')
    df['pass_success'] = df['success'].where(df['play_type'] == 'pass')
    df['run'] = df['play_type'] == 'run'
    df['pass'] = df['play_type'] == 'pass'


    #drive_summary_by_team = one row per drive (game + half + drive + offense + defense)
    #Holds that drive's run/pass play counts, total plays, and average EPA / success rate for runs and passes
    #Sorted by team, year, week, then drive so the shift/expanding steps below walk through drives in order
    drive_summary_by_team = df.groupby(['nflverse_game_id', 'year', 'week', 'half', 'fixed_drive', 'posteam', 'defteam']).agg(
        run_plays = ('run', 'sum'),
        pass_plays = ('pass', 'sum'),
        total_plays = ('play_type', 'size'),
        run_epa_per_play = ('run_epa', 'mean'),
        pass_epa_per_play = ('pass_epa', 'mean'),
        run_success_rate = ('run_success', 'mean'),
        pass_success_rate = ('pass_success', 'mean'),
    ).reset_index().sort_values(['posteam', 'year', 'week', 'fixed_drive'], ascending = True)

    #Sort again so rows are in drive order within each team (note: sort_values returns a sorted copy that is not stored, so this line has no effect)
    drive_summary_by_team.sort_values(['posteam', 'year', 'week', 'fixed_drive'], ascending = True)

    #----Historical Offense----#
    #Season-to-date numbers for the offense going INTO each drive.
    #shift(1) drops the current drive so the model never sees its own result (no leakage),
    #and expanding() then averages everything before it, within the same team and season
    drive_summary_by_team['historical_off_pass_epa_per_play'] = (
        drive_summary_by_team
        .groupby(['posteam', 'year'])['pass_epa_per_play']
        .transform(lambda x: x.shift(1).expanding().mean())
    )

    drive_summary_by_team['historical_off_run_epa_per_play'] = (
        drive_summary_by_team
        .groupby(['posteam', 'year'])['run_epa_per_play']
        .transform(lambda x: x.shift(1).expanding().mean())
    )

    drive_summary_by_team['historical_off_pass_success_rate'] = (
        drive_summary_by_team
        .groupby(['posteam', 'year'])['pass_success_rate']
        .transform(lambda x: x.shift(1).expanding().mean())
    )

    drive_summary_by_team['historical_off_run_success_rate'] = (
        drive_summary_by_team
        .groupby(['posteam', 'year'])['run_success_rate']
        .transform(lambda x: x.shift(1).expanding().mean())
    )

    #Pass tendency = share of plays that were passes, season to date (total passes / total plays, both prior drives only)
    #Done as a ratio of sums instead of a mean of per-drive rates so long drives count for more
    drive_summary_by_team['historical_off_pass_tendency'] = (
        drive_summary_by_team
        .groupby(['posteam', 'year'])['pass_plays']
        .transform(lambda x: x.shift(1).expanding().sum())
        / drive_summary_by_team
        .groupby(['posteam', 'year'])['total_plays']
        .transform(lambda x: x.shift(1).expanding().sum())
    )

    drive_summary_by_team.sort_values(['posteam', 'year', 'week', 'fixed_drive'], ascending = True)
    #Current Stats
    #Half stats: same idea as historical, but only the drives earlier in THIS half of THIS game
    #(grouped by game + offense + half), which captures what the offense is doing today
    drive_summary_by_team['half_pass_epa_per_play'] = (
        drive_summary_by_team
        .groupby(['nflverse_game_id', 'posteam', 'half'])['pass_epa_per_play']
        .transform(lambda x: x.shift(1).expanding().mean())
    )

    drive_summary_by_team['half_run_epa_per_play'] = (
        drive_summary_by_team
        .groupby(['nflverse_game_id', 'posteam', 'half'])['run_epa_per_play']
        .transform(lambda x: x.shift(1).expanding().mean())
    )

    drive_summary_by_team['half_pass_success_rate'] = (
        drive_summary_by_team
        .groupby(['nflverse_game_id', 'posteam', 'half'])['pass_success_rate']
        .transform(lambda x: x.shift(1).expanding().mean())
    )

    drive_summary_by_team['half_run_success_rate'] = (
        drive_summary_by_team
        .groupby(['nflverse_game_id', 'posteam', 'half'])['run_success_rate']
        .transform(lambda x: x.shift(1).expanding().mean())
    )

    drive_summary_by_team['half_pass_tendency'] = (
        drive_summary_by_team
        .groupby(['nflverse_game_id', 'posteam', 'half'])['pass_plays']
        .transform(lambda x: x.shift(1).expanding().sum())
        / drive_summary_by_team
        .groupby(['nflverse_game_id', 'posteam', 'half'])['total_plays']
        .transform(lambda x: x.shift(1).expanding().sum())
    )

    #Game Stats (all prior drives in the same game)
    #Same as the half stats but spanning both halves (grouped by game + offense only)
    drive_summary_by_team['game_pass_epa_per_play'] = (
        drive_summary_by_team
        .groupby(['nflverse_game_id', 'posteam'])['pass_epa_per_play']
        .transform(lambda x: x.shift(1).expanding().mean())
    )

    drive_summary_by_team['game_run_epa_per_play'] = (
        drive_summary_by_team
        .groupby(['nflverse_game_id', 'posteam'])['run_epa_per_play']
        .transform(lambda x: x.shift(1).expanding().mean())
    )

    drive_summary_by_team['game_pass_success_rate'] = (
        drive_summary_by_team
        .groupby(['nflverse_game_id', 'posteam'])['pass_success_rate']
        .transform(lambda x: x.shift(1).expanding().mean())
    )

    drive_summary_by_team['game_run_success_rate'] = (
        drive_summary_by_team
        .groupby(['nflverse_game_id', 'posteam'])['run_success_rate']
        .transform(lambda x: x.shift(1).expanding().mean())
    )

    drive_summary_by_team['game_pass_tendency'] = (
        drive_summary_by_team
        .groupby(['nflverse_game_id', 'posteam'])['pass_plays']
        .transform(lambda x: x.shift(1).expanding().sum())
        / drive_summary_by_team
        .groupby(['nflverse_game_id', 'posteam'])['total_plays']
        .transform(lambda x: x.shift(1).expanding().sum())
    )

    #Data Cleanup
    #Cleanup for drive summary data
    #The first drive of a season / half / game has nothing before it, so those stats are NaN.
    #They get filled with the next best information, in this order:
    #Half data -> historical data (current season, season to date).
    #Historical data -> previous-season team data (same team, full prior season).
    #Previous-season data -> league average (only needed for the first season in the data).
    #League average week 1 -> previous season's final league average (ffill).

    #la_drive_summary_bw_bs = league-wide numbers, one row per (year, week)
    #Holds that week's pass / run EPA and success rate and play counts for the whole league
    la_drive_summary_bw_bs = df.groupby(['year', 'week']).agg(
        pass_epa_per_play = ('pass_epa', 'mean'),
        pass_success_rate = ('pass_success', 'mean'),
        run_epa_per_play = ('run_epa', 'mean'),
        run_success_rate = ('run_success', 'mean'),
        run_plays = ('run', 'sum'),
        pass_plays = ('pass', 'sum'),
        total_plays = ('play_type', 'size')
    ).sort_index().reset_index()

    #League average going INTO each week of the season (season to date, weeks before this one only)
    #Weighted by play counts: (weekly average x number of plays) summed, divided by total plays
    la_drive_summary_bw_bs['league_average_off_pass_epa_per_play'] = (
        la_drive_summary_bw_bs
        .groupby('year')
        .apply(lambda g: (
            (g['pass_epa_per_play'] * g['pass_plays'])
            .shift(1).expanding().sum()
            /
            g['pass_plays'].shift(1).expanding().sum()
        ))
        .reset_index(level=0, drop=True)
    )

    la_drive_summary_bw_bs['league_average_off_run_epa_per_play'] = (
        la_drive_summary_bw_bs
        .groupby('year')
        .apply(lambda g: (
            (g['run_epa_per_play'] * g['run_plays'])
            .shift(1).expanding().sum()
            /
            g['run_plays'].shift(1).expanding().sum()
        ))
        .reset_index(level=0, drop=True)
    )

    la_drive_summary_bw_bs['league_average_off_pass_success_rate'] = (
        la_drive_summary_bw_bs
        .groupby('year')
        .apply(lambda g: (
            (g['pass_success_rate'] * g['pass_plays'])
            .shift(1).expanding().sum()
            /
            g['pass_plays'].shift(1).expanding().sum()
        ))
        .reset_index(level=0, drop=True)
    )

    la_drive_summary_bw_bs['league_average_off_run_success_rate'] = (
        la_drive_summary_bw_bs
        .groupby('year')
        .apply(lambda g: (
            (g['run_success_rate'] * g['run_plays'])
            .shift(1).expanding().sum()
            /
            g['run_plays'].shift(1).expanding().sum()
        ))
        .reset_index(level=0, drop=True)
    )

    la_drive_summary_bw_bs['league_average_off_pass_tendency'] = (
        la_drive_summary_bw_bs
        .groupby('year')
        .apply(lambda g: (
            g['pass_plays'].shift(1).expanding().sum()
            /
            g['total_plays'].shift(1).expanding().sum()
        ))
        .reset_index(level=0, drop=True)
    )


    #Inject previous league average season values (2017-2024)
    #Week 1 of each season has no prior weeks, so ffill carries the last available value forward
    la_drive_summary_bw_bs = la_drive_summary_bw_bs.ffill()

    #The four per-play metrics every team / league table tracks
    THE_CORE_4 = [
        'pass_epa_per_play',
        'run_epa_per_play',
        'pass_success_rate',
        'run_success_rate'
    ]

    #The raw weekly columns that get dropped once the league averages are computed
    TC6 = [
        'run_plays',
        'pass_plays',
        'total_plays',
        'pass_epa_per_play',
        'run_epa_per_play',
        'pass_success_rate',
        'run_success_rate'
    ]

    #Column groups of drive_summary_by_team by prefix, so each group can be gap-filled in a loop below
    #HIO = historical offense, HID = historical defense, HA = half, GA = game
    #(the historical_def columns do not exist yet, so HID_COLUMNS is collected later, right before it is used)
    HIO_COLUMNS = drive_summary_by_team.columns[
        drive_summary_by_team.columns.str.startswith('historical_off')
    ]

    HA_COLUMNS = drive_summary_by_team.columns[
        drive_summary_by_team.columns.str.startswith('half_')
    ]


    GA_COLUMNS = drive_summary_by_team.columns[
        drive_summary_by_team.columns.str.startswith('game_')
    ]

    #la_clean = league-by-week table with only the league_average_* columns (raw weekly columns removed)
    la_clean = la_drive_summary_bw_bs.drop(columns=TC6)

    #The core four plus pass tendency
    THE_CORE_5 = THE_CORE_4 + ['pass_tendency']

    #Team-level previous-season averages (pass tendency is a rate, not a mean of rates)
    #season_team_stats = one row per (team, year) with that team's full-season average of each core metric
    season_team_stats = (
        drive_summary_by_team
        .groupby(['posteam', 'year'])[THE_CORE_4]
        .mean()
        .reset_index()
    )

    #season_team_totals = one row per (team, year) with total pass plays and total plays
    #Used to get an exact season pass tendency (total passes / total plays)
    season_team_totals = (
        drive_summary_by_team
        .groupby(['posteam', 'year'])[['pass_plays', 'total_plays']]
        .sum()
        .reset_index()
    )
    season_team_totals['pass_tendency'] = (
        season_team_totals['pass_plays'] / season_team_totals['total_plays']
    )

    #Combine the averages with pass tendency, then create previous_season_* columns
    #by shifting each team's rows down one year (so 2018 rows hold the team's 2017 values)
    season_team_stats = (
        season_team_stats
        .merge(season_team_totals[['posteam', 'year', 'pass_tendency']], on=['posteam', 'year'])
        .sort_values(['posteam', 'year'])
    )
    for column in THE_CORE_5:
        season_team_stats[f'previous_season_{column}'] = (
            season_team_stats.groupby('posteam')[column].shift(1)
        )

    #unified_h_drive_stats = drive_summary_by_team (one row per drive) plus the league average for that
    #week and the team's previous-season numbers, so every drive has all fallback values side by side
    unified_h_drive_stats = (
        drive_summary_by_team
        .merge(la_clean, on=['week', 'year'], how='left')
        .merge(
            season_team_stats[
                ['posteam', 'year']
                + [f'previous_season_{column}' for column in THE_CORE_5]
            ],
            on=['posteam', 'year'],
            how='left',
            validate='many_to_one',
        )
        .drop(columns=TC6)
    )

    #League average defense "allowed" = what the average offense produced
    #EPA allowed equals the offense's EPA; success rate allowed is 1 - the offense's success rate
    for column in THE_CORE_4:
        prefix = 'league_average_'
        unified_h_drive_stats[prefix + 'def_' + column + '_allowed'] = (
            unified_h_drive_stats[prefix + 'off_' + column]
            if 'epa' in column
            else 1 - unified_h_drive_stats[prefix + 'off_' + column]
        )

    #Fill historical offense gaps: this season's value, else previous season's, else league average
    for column in HIO_COLUMNS:
        metric = column.split('historical_off_')[1]
        previous_column = f'previous_season_{metric}'
        league_column = f'league_average_{column.split("historical_")[1]}'
        unified_h_drive_stats[column] = (
            unified_h_drive_stats[column]
            .fillna(unified_h_drive_stats[previous_column])
            .fillna(unified_h_drive_stats[league_column])
        )

    #Historical defense "allowed" columns, mirroring the offense (EPA as-is, success rate as 1 - rate)
    for column in THE_CORE_4:
        prefix = 'historical_'
        unified_h_drive_stats[prefix + 'def_' + column + '_allowed'] = (
            unified_h_drive_stats[prefix + 'off_' + column]
            if 'epa' in column
            else 1 - unified_h_drive_stats[prefix + 'off_' + column]
        )

    #Fill any remaining historical defense gaps with the league average allowed
    #HID_COLUMNS is collected here, after the historical_def_*_allowed columns have been created above
    HID_COLUMNS = unified_h_drive_stats.columns[
        unified_h_drive_stats.columns.str.startswith('historical_def')
    ]

    for column in HID_COLUMNS:
        metric = column.split('historical_def_')[1].replace('_allowed', '')
        league_column = f'league_average_off_{metric}'

        unified_h_drive_stats[column] = unified_h_drive_stats[column].fillna(
            unified_h_drive_stats[league_column]
            if 'epa' in metric
            else 1 - unified_h_drive_stats[league_column]
        )

    #Half gaps (first drive of a half) -> fall back to the historical offense value
    for column in HA_COLUMNS:
        historical_column = f'historical_off_{column.split("half_")[1]}'
        unified_h_drive_stats[column] = unified_h_drive_stats[column].fillna(
            unified_h_drive_stats[historical_column]
        )

    #Game gaps (first drive of a game) -> fall back to the historical offense value
    for column in GA_COLUMNS:
        historical_column = f'historical_off_{column.removeprefix("game_")}'
        unified_h_drive_stats[column] = unified_h_drive_stats[column].fillna(
            unified_h_drive_stats[historical_column]
        )

    #Bring the drive-level stats onto every play (left join on game, year, week, half, drive, teams)
    #Every play in a drive gets the same drive-level numbers. fixed_drive is dropped after the merge.
    #(the first line returns a copy without defteam that is never stored, so it has no effect)
    unified_h_drive_stats.drop(columns = 'defteam')
    df = df.copy().merge(unified_h_drive_stats, how = 'left', on = ['nflverse_game_id', 'year', 'week', 'half', 'fixed_drive', 'posteam', 'defteam']).drop(columns = 'fixed_drive')

    """
    FEATURES: DOWN, DISTANCE, YARD_LINE, SCORE_DIFF, TO_REMAINING,
    """
    #Clean types and drop rows missing the key columns
    df["down"] = df["down"].astype(int)

    #Distance buckets: 1-2, 3-6, 7-10, 11+
    #Gives the model (and the bucketed stats below) a coarse "how long is the play" category
    df["distance_bucket"] = pd.cut(
        df["ydstogo"],
        bins=[0, 2, 6, 10, float("inf")],
        labels=["short", "medium", "long", "very_long"],
    )

    #Other features
    #is_second_half / is_OT = which part of the game, is_pass = the target the models predict (1 = pass, 0 = run)
    #is_4_minute = between 4:00 and 2:01 left in the half, is_2_minute = 2:00 or less left in the half
    #two_minute_drill = 2 minutes left in the second half while tied or trailing
    #need_a_TD = offense trails by 7+ points, so it is at least a touchdown behind
    df["is_second_half"] = (df["half"] == 2).astype(int)
    df["is_OT"] = (df['half'] == 3).astype(int)
    df["is_pass"] = (df["play_type"] == "pass").astype(int)
    df["is_4_minute"] = (df["half_seconds_remaining"].between(121, 240)).astype(int)
    df["is_2_minute"] = (df["half_seconds_remaining"] <= 120).astype(int)
    df["two_minute_drill"] = ((df['is_2_minute'] == 1) & (df['score_differential'] <= 0) & (df['half'] == 2)).astype(int)
    df['need_a_TD'] = (df['score_differential'] <= -7).astype(int)

    #Situation-adjusted features within down & distance bucket
    #The drive-level stats above blend all situations together. These recompute the same stats separately for
    #each (down, distance bucket), e.g. "how often does this team pass on 3rd and long", at the play level.
    BUCKET_KEYS = ['down', 'distance_bucket']

    #Maps the play-level column to average (key) -> the name used for the output feature (value)
    BUCKET_METRICS = {
        'is_pass': 'pass_tendency',
        'pass_epa': 'pass_epa_per_play',
        'run_epa': 'run_epa_per_play',
        'pass_success': 'pass_success_rate',
        'run_success': 'run_success_rate',
    }

    #Drive-level columns that will be replaced by the bucketed versions (kept first in `overall` as fallback values)
    BUCKET_COLUMNS = (
        [f'historical_off_{name}' for name in BUCKET_METRICS.values()]
        + [f'half_{name}' for name in BUCKET_METRICS.values()]
        + [f'league_average_off_{name}' for name in BUCKET_METRICS.values()]
        + [f'previous_season_{name}' for name in BUCKET_METRICS.values()]
        + [f'game_{name}' for name in BUCKET_METRICS.values()]
    )

    #The subset that is saved onto df as adjusted_* features (previous_season is only a fallback, not a feature)
    ADJUSTED_COLUMNS = (
        [f'historical_off_{name}' for name in BUCKET_METRICS.values()]
        + [f'half_{name}' for name in BUCKET_METRICS.values()]
        + [f'league_average_off_{name}' for name in BUCKET_METRICS.values()]
        + [f'game_{name}' for name in BUCKET_METRICS.values()]
    )

    df = df.reset_index(drop = True)

    #work = a copy of df, one row per play, in true chronological order (year, week, game, play order)
    #play_order remembers each play's position in df so results can be matched back at the end
    work = df.copy()
    work['play_order'] = work.index
    work = work.sort_values(['year', 'week', 'nflverse_game_id', 'play_order'])

    #overall = the drive-level (non-bucketed) values, saved as the fallback when a bucket has no history yet
    #Then the drive-level columns are dropped from work so the bucketed versions can take their names
    overall = work[BUCKET_COLUMNS].copy()
    work = work.drop(columns = BUCKET_COLUMNS)

    for metric, name in BUCKET_METRICS.items():
        #Historical (season to date) within the (down, distance bucket), prior plays only
        g = work.groupby(['posteam', 'year'] + BUCKET_KEYS, observed = True)
        work[f'historical_off_{name}'] = (
            g[metric].transform(lambda x: x.shift(1).expanding().sum())
            / g[metric].transform(lambda x: x.shift(1).expanding().count())
        )

        #Half stats within the bucket (prior plays in the same half of the same game)
        g = work.groupby(['nflverse_game_id', 'posteam', 'half'] + BUCKET_KEYS, observed = True)
        work[f'half_{name}'] = (
            g[metric].transform(lambda x: x.shift(1).expanding().sum())
            / g[metric].transform(lambda x: x.shift(1).expanding().count())
        )

        #la_bucket = league totals per (year, week, down, distance bucket): sum and count of the metric
        #Turned into a running league average that only uses weeks before the current one
        la_bucket = (
            work.groupby(['year', 'week'] + BUCKET_KEYS, observed = True)
            .agg(metric_sum = (metric, 'sum'), metric_count = (metric, 'count'))
            .reset_index()
            .sort_values(['year', 'week'])
        )
        g = la_bucket.groupby(['year'] + BUCKET_KEYS, observed = True)
        la_bucket[f'league_average_off_{name}'] = (
            g['metric_sum'].transform(lambda x: x.shift(1).expanding().sum())
            / g['metric_count'].transform(lambda x: x.shift(1).expanding().sum())
        )
        #Week 1 values are empty, so carry the last available value forward within each bucket
        la_bucket = la_bucket.sort_values(['year', 'week']).reset_index(drop = True)
        la_bucket[f'league_average_off_{name}'] = (
            la_bucket.groupby(BUCKET_KEYS, observed = True)[f'league_average_off_{name}'].ffill()
        )

        #Attach the league average to each play by (year, week, down, distance bucket)
        work = work.merge(
            la_bucket[['year', 'week'] + BUCKET_KEYS + [f'league_average_off_{name}']],
            on = ['year', 'week'] + BUCKET_KEYS, how = 'left', validate = 'many_to_one'
        )

        #Game stats within the bucket (prior plays in the same game, both halves)
        g = work.groupby(['nflverse_game_id', 'posteam'] + BUCKET_KEYS, observed = True)
        work[f'game_{name}'] = (
            g[metric].transform(lambda x: x.shift(1).expanding().sum())
            / g[metric].transform(lambda x: x.shift(1).expanding().count())
        )

    #season_bucket = one row per (team, year, down, distance bucket) with the sum and count of each metric,
    #turned into full-season averages, then shifted a year to become previous_season_* values
    season_bucket = (
        work.groupby(['posteam', 'year'] + BUCKET_KEYS, observed = True)
        .agg(**{f'{metric}_sum': (metric, 'sum') for metric in BUCKET_METRICS},
             **{f'{metric}_count': (metric, 'count') for metric in BUCKET_METRICS})
        .reset_index()
        .sort_values(['posteam', 'year'])
    )
    for metric, name in BUCKET_METRICS.items():
        season_bucket[name] = season_bucket[f'{metric}_sum'] / season_bucket[f'{metric}_count']
        season_bucket[f'previous_season_{name}'] = (
            season_bucket.groupby(['posteam'] + BUCKET_KEYS, observed = True)[name].shift(1)
        )

    #Attach each team's previous-season bucket averages to every play
    work = work.merge(
        season_bucket[['posteam', 'year'] + BUCKET_KEYS
                      + [f'previous_season_{name}' for name in BUCKET_METRICS.values()]],
        on = ['posteam', 'year'] + BUCKET_KEYS, how = 'left', validate = 'many_to_one'
    )
    #The merges reset the index, so put the original df index back before lining up with `overall`
    work.index = overall.index

    #Gap filling: a bucket with no history yet falls back to the next best value
    #league / previous season -> the drive-level (overall) value
    #historical -> previous season -> overall, half -> historical -> overall, game -> historical -> overall
    for name in BUCKET_METRICS.values():
        league_column = f'league_average_off_{name}'
        previous_column = f'previous_season_{name}'
        historical_column = f'historical_off_{name}'
        half_column = f'half_{name}'
        game_column = f'game_{name}'                      # NEW (1): define the column name

        work[league_column] = work[league_column].fillna(overall[league_column])
        work[previous_column] = work[previous_column].fillna(overall[previous_column])
        work[historical_column] = (
            work[historical_column]
            .fillna(work[previous_column])
            .fillna(overall[historical_column])
        )
        work[half_column] = (
            work[half_column]
            .fillna(work[historical_column])
            .fillna(overall[half_column])
        )
        work[game_column] = (                             # NEW (2): fill the gaps
            work[game_column]
            .fillna(work[historical_column])
            .fillna(overall[game_column])
        )

    #Add the bucket-adjusted features onto df with an adjusted_ prefix (aligned by index)
    df = pd.concat(
        [df, work[ADJUSTED_COLUMNS].rename(columns = lambda column: f'adjusted_{column}')],
        axis = 1
    )


    #Game-to-date stats at the play level (all prior plays in the same game)
    #game_work = a slim copy of work (ids, the raw metrics, and historical values) for building game stats
    #WITHOUT splitting by down / distance bucket, so these are overall in-game numbers
    game_work = work[['play_order', 'nflverse_game_id', 'posteam',
                      *BUCKET_METRICS.keys(),
                      *[f'historical_off_{name}' for name in BUCKET_METRICS.values()]]].copy()
    game_work = game_work.sort_values(['nflverse_game_id', 'play_order'])

    for metric, name in BUCKET_METRICS.items():
        g = game_work.groupby(['nflverse_game_id', 'posteam'], observed = True)
        game_work[f'game_{name}'] = (
            g[metric].transform(lambda x: x.shift(1).expanding().sum())
            / g[metric].transform(lambda x: x.shift(1).expanding().count())
        )

    #First play of a game has no earlier plays -> use the team's historical value, then the overall average
    for name in BUCKET_METRICS.values():
        game_column = f'game_{name}'
        historical_column = f'historical_off_{name}'
        game_work[game_column] = (
            game_work[game_column]
            .fillna(game_work[historical_column])
            .fillna(game_work[historical_column].mean())
        )

    #Index by play_order and write back onto df, which overwrites the earlier drive-level game_* columns
    game_work = game_work.set_index('play_order')
    for name in BUCKET_METRICS.values():
        df[f'game_{name}'] = game_work[f'game_{name}'].reindex(df.index)

    #Simple weather flags from the weather description text
    #The text looks like "Cloudy Temp: 52° F, Humidity: 70%, Wind: ..." so everything after "Temp:" is cut off
    desc = df['weather'].str.split("Temp:").str[0].str.strip()

    #Mentions rain, unless the wording is hedged (forecasts / chances do not count as actual rain)
    is_rain = desc.str.contains('rain', case=False, na=False)
    hedged_rain = desc.str.contains(
        r'chance|change of|likely|forecast|threat|rain expected|rain possible',
        case=False, na=False
    )

    #Same for snow
    is_snow = desc.str.contains('snow', case=False, na=False)
    hedged_snow = desc.str.contains(
        r'chance|change of|likely|forecast|threat|snow expected|snow possible',
        case=False, na=False
    )

    df['weather_is_snowing'] = (is_snow & ~hedged_snow).astype(int)
    df['weather_is_raining'] = (is_rain & ~hedged_rain).astype(int)

    #Weather features
    #Pull roof and temperature per game, then derive weather indicators
    #games = one row per game_id with the roof type and temperature from the raw play-by-play
    games = pbp_raw[
        ["game_id", "roof", "temp"]
    ].drop_duplicates("game_id").copy()

    games["game_id"] = games["game_id"].astype(str)
    games = games.set_index("game_id")

    ids = df["nflverse_game_id"].astype(str)

    #Sanity check: nearly every play's game id must exist in the lookup, otherwise the id formats do not match
    match = ids.isin(games.index).mean()

    if match < 0.90:
        raise ValueError("Game IDs do not match")

    #Map each play to its game's roof and temperature (temperature is NaN when it was not recorded)
    df["roof"] = ids.map(games["roof"])
    df["temperature"] = pd.to_numeric(
        ids.map(games["temp"]), errors="coerce"
    )

    roof = df["roof"].astype("string").str.lower()

    #inside = dome / closed roof, outside = outdoors / open roof (anything else is unknown)
    inside = roof.isin(["dome", "closed"])
    outside = roof.isin(["outdoors", "open"])

    df["is_indoor"] = inside.astype(int)

    #Wind in mph, forced to 0 for indoor games (the raw value is blank there)
    wind = pd.to_numeric(df["wind"], errors="coerce")
    df["wind_mph"] = wind.mask(inside, 0)

    df["wind_missing"] = df["wind_mph"].isna().astype(int)

    #Wind tiers: Light < 10, Normal 10-15, Heavy 15-20, Severe 20+ mph. Missing wind -> Unknown
    df["wind_tier"] = pd.cut(
        df["wind_mph"],
        bins=[-0.001, 10, 15, 20, float("inf")],
        labels=["Light", "Normal", "Heavy", "Severe"],
        right=False
    ).astype("object").fillna("Unknown")

    #Indoor games get their own tier, and games with an unknown roof type are Unknown
    df.loc[inside, "wind_tier"] = "Indoor"
    df.loc[~(inside | outside), "wind_tier"] = "Unknown"

    df["temp_missing"] = df["temperature"].isna().astype(int)

    #Lowercased weather description with the temperature / humidity part removed
    desc = (
        df["weather"].fillna("").astype(str)
        .str.split(r"(?i)\btemp\s*:", n=1, regex=True)
        .str[0].str.strip().str.lower()
    )

    #Rain detection: "snow showers" is treated as snow and "freezing rain" is removed so neither counts as plain rain
    rain_text = desc.str.replace(
        r"\bsnow\s+showers?\b", "snow", regex=True
    ).str.replace("freezing rain", "", regex=False)

    rain = rain_text.str.contains(
        r"\b(rain|raining|rainy|drizzle|showers?|thunderstorms?)\b"
    ) & ~desc.str.contains("no rain|without rain")

    snow = desc.str.contains(
        r"\b(snow|snowing|snowy|blizzard|flurries)\b"
    ) & ~desc.str.contains("no snow|without snow")

    ice = desc.str.contains(
        "sleet|freezing rain|ice pellets"
    )

    hail = desc.str.contains(r"\bhail|hailstones?\b")

    mix = desc.str.contains(
        "wintry mix|wintery mix|mixed precipitation"
    )

    #maybe = hedged wording (chance, forecast, expected, ...) -> too uncertain to call, labeled Unknown
    maybe = desc.str.contains(
        "chance|possible|likely|forecast|expected|threat|risk"
    )

    dry = desc.str.contains(
        "sunny|clear|cloudy|overcast|fair|dry|foggy|windy|breezy"
    )

    #How many different precipitation types are mentioned (2+ is treated as mixed precipitation)
    count = (
        rain.astype(int) + snow.astype(int) +
        ice.astype(int) + hail.astype(int)
    )

    #weather_type: the FIRST matching condition below wins, so the order of the two lists matters
    df["weather_type"] = np.select(
        [
            inside,
            ~(inside | outside) | (desc == ""),
            maybe,
            mix | (count >= 2),
            ice,
            snow,
            hail,
            rain,
            dry
        ],
        [
            "Indoor",
            "Unknown",
            "Unknown",
            "Mixed Precipitation",
            "Sleet / Freezing Rain",
            "Snow",
            "Hail",
            "Rain",
            "No Precipitation"
        ],
        default="Unknown"
    )

    df["weather_unknown"] = (
        df["weather_type"] == "Unknown"
    ).astype(int)

    #Saving the wrangled data
    #df is now the final modeling table: one row per run/pass play with all the features above.
    #This is the file base_model and the other model notebooks load
    df.to_parquet('data/wrangled_df_adjusted.parquet', index = False)

    return df
