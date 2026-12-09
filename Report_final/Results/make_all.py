"""Compute every table and number and draw every figure of the results chapter into output/.

    python make_all.py
"""
import fig_box_rms_per_lap
import fig_error_10_seeds
import fig_error_added
import fig_manager_health
import fig_map_best_seed
import fig_mean_error
import fig_mean_error_linear
import fig_seed7_no_health_checks
import fig_tracks_lap1
import fig_tracks_both_laps
import make_tables
import numbers_in_text

if __name__ == "__main__":
    make_tables.main()
    numbers_in_text.main()
    # the figures in the order of the chapter
    fig_box_rms_per_lap.main()
    fig_mean_error.main()
    fig_mean_error_linear.main()
    fig_error_10_seeds.main()
    fig_tracks_lap1.main()
    fig_tracks_both_laps.main()
    fig_map_best_seed.main()
    fig_manager_health.main()
    fig_error_added.main()
    fig_seed7_no_health_checks.main()
