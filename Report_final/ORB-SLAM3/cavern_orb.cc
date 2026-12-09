/**
 * CAVERN (TPK4560): ORB-SLAM3 on a Godot cave run, offline, mono-inertial or stereo-inertial.
 *
 *   cavern_orb <vocab> <settings.yaml> <run folder> <mono|stereo> <out.csv> [t0] [t1]
 *
 * Reads <run>/camera/camera_sensor_timestamps.csv (+ camera_right/ for stereo) and <run>/imu.csv
 * (t_s, accel_x..z, gyro_x..z; body FRD). Writes one line per image:
 *   t, state, n_tracked, map_id, tx, ty, tz, qx, qy, qz, qw     (T_wc: camera in ORB's world frame)
 * state: ORB-SLAM3 tracking state (2 = OK, 3 = RECENTLY_LOST, 4 = LOST, 0/1 = not initialised);
 * n_tracked: map points tracked in this frame; map_id: the Atlas map (a new one after tracking is lost).
 *
 * Options (environment variables and extra output):
 *   $CAVERN_IMU        IMU file instead of <run>/imu.csv (one file per noise seed)
 *   $CAVERN_LOOP_LOG   place recognitions accepted by ORB-SLAM3 (LoopClosing.cc: CavernLogPR); the header is
 *                      written here: type, applied, t_cur, t_match, map_cur, map_match, scale, T_mc (t, q)
 *   <out>.changes.csv  times at which ORB-SLAM3 made a big change to its map (loop correction, merge, full BA):
 *                      a relative pose spanning such a time is not a pure motion
 */
#include <cstdlib>
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/core/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "ImuTypes.h"
#include "System.h"

using namespace std;

static bool read_frames(const string& dir, const string& prefix, vector<double>& t, vector<string>& f) {
    ifstream in(dir + "/" + prefix + "_timestamps.csv");
    if (!in) return false;
    string line;
    getline(in, line);
    while (getline(in, line)) {
        stringstream ss(line);
        string fr, ts;
        getline(ss, fr, ',');
        getline(ss, ts, ',');
        int n = stoi(fr);
        char buf[32];
        snprintf(buf, sizeof(buf), "%06d", n);
        string base = dir + "/" + prefix + "_" + buf;
        string path = base + ".jpg";
        ifstream test(path);
        if (!test) path = base + ".png";
        t.push_back(stod(ts));
        f.push_back(path);
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 6) {
        cerr << "usage: cavern_orb vocab settings run mono|stereo out.csv [t0] [t1]" << endl;
        return 1;
    }
    string vocab = argv[1], settings = argv[2], run = argv[3], mode = argv[4], out = argv[5];
    double t0 = argc > 6 ? atof(argv[6]) : -1e9, t1 = argc > 7 ? atof(argv[7]) : 1e9;
    bool stereo = mode == "stereo";

    vector<double> tl, tr;
    vector<string> fl, fr;
    if (!read_frames(run + "/camera", "camera_sensor", tl, fl)) { cerr << "no camera" << endl; return 1; }
    if (stereo && !read_frames(run + "/camera_right", "camera_right", tr, fr)) { cerr << "no right camera" << endl; return 1; }

    vector<double> ti;
    vector<cv::Point3f> acc, gyr;
    {
        const char* imu_env = getenv("CAVERN_IMU");
        ifstream in(imu_env ? string(imu_env) : run + "/imu.csv");
        if (!in) { cerr << "no imu file" << endl; return 1; }
        string line;
        getline(in, line);
        while (getline(in, line)) {
            stringstream ss(line);
            string v;
            double x[7];
            for (int i = 0; i < 7; ++i) { getline(ss, v, ','); x[i] = stod(v); }
            ti.push_back(x[0]);
            acc.emplace_back(x[1], x[2], x[3]);
            gyr.emplace_back(x[4], x[5], x[6]);
        }
    }
    cout << "images " << fl.size() << ", imu " << ti.size() << endl;

    if (const char* lp = getenv("CAVERN_LOOP_LOG")) {
        ofstream lh(lp);
        lh << "type,applied,t_cur,t_match,map_cur,map_match,scale,tx,ty,tz,qx,qy,qz,qw" << endl;
    }
    ofstream oc(out + ".changes.csv");
    oc << "t,map_id" << endl;
    oc << fixed << setprecision(6);
    ORB_SLAM3::System SLAM(vocab, settings, stereo ? ORB_SLAM3::System::IMU_STEREO : ORB_SLAM3::System::IMU_MONOCULAR, false);
    ofstream o(out);
    o << "t,state,n_tracked,map_id,tx,ty,tz,qx,qy,qz,qw" << endl;
    o << fixed << setprecision(6);

    size_t j = 0, k = 0;
    while (j < ti.size() && ti[j] <= tl[0]) ++j;    // IMU before the first image is not used
    for (size_t i = 0; i < fl.size(); ++i) {
        double t = tl[i];
        if (t < t0 || t > t1) {
            while (j < ti.size() && ti[j] <= t) ++j;
            continue;
        }
        vector<ORB_SLAM3::IMU::Point> meas;
        while (j < ti.size() && ti[j] <= t) {
            meas.emplace_back(acc[j].x, acc[j].y, acc[j].z, gyr[j].x, gyr[j].y, gyr[j].z, ti[j]);
            ++j;
        }
        cv::Mat im = cv::imread(fl[i], cv::IMREAD_GRAYSCALE);
        if (im.empty()) { cerr << "cannot read " << fl[i] << endl; continue; }
        Sophus::SE3f Tcw;
        if (stereo) {
            while (k + 1 < tr.size() && fabs(tr[k + 1] - t) < fabs(tr[k] - t)) ++k;
            cv::Mat imr = cv::imread(fr[k], cv::IMREAD_GRAYSCALE);
            Tcw = SLAM.TrackStereo(im, imr, t, meas);
        } else {
            Tcw = SLAM.TrackMonocular(im, t, meas);
        }
        int state = SLAM.GetTrackingState();
        if (SLAM.MapChanged()) { oc << t << "," << SLAM.CavernMapId() << "\n"; oc.flush(); }
        vector<ORB_SLAM3::MapPoint*> mp = SLAM.GetTrackedMapPoints();
        int n = count_if(mp.begin(), mp.end(), [](ORB_SLAM3::MapPoint* p) { return p != nullptr; });
        Sophus::SE3f Twc = Tcw.inverse();
        Eigen::Vector3f p = Twc.translation();
        Eigen::Quaternionf q = Twc.unit_quaternion();
        o << t << "," << state << "," << n << "," << SLAM.CavernMapId() << "," << p.x() << "," << p.y() << ","
          << p.z() << "," << q.x() << "," << q.y() << "," << q.z() << "," << q.w() << "\n";
        if (i % 500 == 0) { cout << "t " << t << " state " << state << " tracked " << n << endl; o.flush(); }
    }
    o.close();
    SLAM.Shutdown();
    return 0;
}
