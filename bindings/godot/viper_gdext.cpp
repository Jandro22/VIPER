// viper_gdext.cpp - Godot 4 GDExtension wrapper around libviper (+ optional ONNX Runtime pilot).
// STATUS: skeleton, NOT compiled in the dev environment (godot-cpp / onnxruntime SDK not installed there).
// Coordinate map NED -> Godot: gx = East(y), gy = Up(-z), gz = -North(-x).
#include <godot_cpp/godot.hpp>
#include <godot_cpp/classes/node3d.hpp>
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/dictionary.hpp>
#include <godot_cpp/variant/packed_vector3_array.hpp>
#include <godot_cpp/variant/transform3d.hpp>
#include <godot_cpp/variant/quaternion.hpp>
#include <cstring>
#include <vector>

extern "C" {
#include "viper_live.h"
#include "viper_sim.h"
}
#ifdef VIPER_USE_ONNX
#include <onnxruntime_cxx_api.h>
#endif

using namespace godot;

static inline Vector3 ned_to_godot(const float p[3]) { return Vector3(p[1], -p[2], -p[0]); }

class ViperSimNode : public Node3D {
    GDCLASS(ViperSimNode, Node3D)
    ViperEnv *env = nullptr;
    ViperCmd player{};
#ifdef VIPER_USE_ONNX
    Ort::Env ort_env{ORT_LOGGING_LEVEL_WARNING, "viper"};
    Ort::Session *session = nullptr;
    std::vector<std::vector<float>> hidden; // per-jet GRU state
#endif

protected:
    static void _bind_methods() {
        ClassDB::bind_method(D_METHOD("init_scenario", "scenario", "curriculum", "arcade", "seed"), &ViperSimNode::init_scenario);
        ClassDB::bind_method(D_METHOD("step", "delta"), &ViperSimNode::step);
        ClassDB::bind_method(D_METHOD("get_jet_count"), &ViperSimNode::get_jet_count);
        ClassDB::bind_method(D_METHOD("get_jet_transform", "i"), &ViperSimNode::get_jet_transform);
        ClassDB::bind_method(D_METHOD("get_jet_state", "i"), &ViperSimNode::get_jet_state);
        ClassDB::bind_method(D_METHOD("get_missiles"), &ViperSimNode::get_missiles);
        ClassDB::bind_method(D_METHOD("get_hud", "jet"), &ViperSimNode::get_hud);
        ClassDB::bind_method(D_METHOD("set_player_input", "jet", "nz_or_rate", "roll_rate", "throttle", "afterburner", "gear", "brake", "weapon"), &ViperSimNode::set_player_input);
        ClassDB::bind_method(D_METHOD("set_intent", "jet", "mode", "weapons_free", "aggressiveness", "waypoint", "alt", "speed"), &ViperSimNode::set_intent);
        ClassDB::bind_method(D_METHOD("load_pilot", "onnx_path"), &ViperSimNode::load_pilot);
    }

public:
    ~ViperSimNode() { delete env; }

    void init_scenario(int scenario, int curriculum, bool arcade, int seed) {
        delete env;
        env = new ViperEnv();
        std::memset((void *)env, 0, sizeof(ViperEnv));
        viper_live_init(env, (uint32_t)seed, 2, scenario, curriculum, arcade);
    }
    void step(double delta) { if (env) viper_step_live(env, (float)delta); }
    int get_jet_count() const { return env ? env->n_jets : 0; }

    Transform3D get_jet_transform(int i) const {
        ViperJetView v;
        if (!env || !viper_get_jet(env, i, &v)) return Transform3D();
        // NED body quaternion (w,x,y,z) re-expressed in Godot axes (x=East, y=Up, z=-North)
        Quaternion q(v.quat[2], -v.quat[3], -v.quat[1], v.quat[0]);
        return Transform3D(Basis(q), ned_to_godot(v.pos));
    }
    Dictionary get_jet_state(int i) const {
        Dictionary d; ViperJetView v;
        if (!env || !viper_get_jet(env, i, &v)) return d;
        d["alive"] = (bool)v.alive; d["wow"] = (bool)v.wow; d["team"] = (int)v.team;
        d["gear"] = v.gear; d["elevator"] = v.elevator; d["aileron"] = v.aileron; d["rudder"] = v.rudder;
        d["speedbrake"] = v.speedbrake; d["afterburner"] = v.afterburner; d["throttle"] = v.throttle;
        d["nz"] = v.nz; d["alpha"] = v.alpha; d["mach"] = v.mach; d["agl"] = v.agl; d["fuel"] = v.fuel;
        d["gun"] = (int)v.gun; d["amraam"] = (int)v.amraam; d["aim9"] = (int)v.aim9; d["harm"] = (int)v.harm; d["bomb"] = (int)v.bomb;
        return d;
    }
    PackedVector3Array get_missiles() const {
        PackedVector3Array a; ViperEntityView v;
        for (int m = 0; env && m < VIPER_MAX_MISSILES; m++)
            if (viper_get_entity(env, VIPER_ENT_MISSILE, m, &v)) a.push_back(ned_to_godot(v.pos));
        return a;
    }
    Dictionary get_hud(int jet) const {
        Dictionary d; ViperHud h;
        if (!env || !viper_get_hud(env, jet, &h)) return d;
        d["n_tracks"] = h.n_tracks; d["n_rwr"] = h.n_rwr; d["ccip_valid"] = (bool)h.ccip_valid;
        d["ccip"] = ned_to_godot(h.ccip); d["ils_loc"] = h.ils_loc; d["ils_gs"] = h.ils_gs; d["atc"] = (int)h.atc;
        return d;
    }
    void set_player_input(int jet, float pitch, float roll, float throttle, float ab, bool gear, float brake, int weapon) {
        if (!env) return;
        player.pitch = pitch; player.roll = roll; player.throttle = throttle; player.ab = ab;
        player.gear = gear; player.brake_l = player.brake_r = brake; player.nws = roll; player.rudder = 0;
        viper_set_player(env, jet, &player, weapon, 0);
    }
    void set_intent(int jet, int mode, bool wf, float aggr, Vector3 wp, float alt, float speed) {
        if (env) viper_set_intent(env, jet, mode, wf ? 1 : 0, aggr, -wp.z, wp.x, -wp.y, alt, speed);
    }
    bool load_pilot(const String &path) {
#ifdef VIPER_USE_ONNX
        Ort::SessionOptions so; so.SetIntraOpNumThreads(1);
        delete session;
        session = new Ort::Session(ort_env, path.utf8().get_data(), so);
        hidden.assign(VIPER_MAX_JETS, std::vector<float>(128, 0.f));
        if (env) viper_set_ai_hook(env, &ViperSimNode::ai_hook_tramp, this);
        return true;
#else
        return false; // built without ONNX Runtime
#endif
    }
#ifdef VIPER_USE_ONNX
    static void ai_hook_tramp(ViperEnv *e, int jet, ViperCmd *cmd, int *w, int *cm, void *user) {
        ViperSimNode *self = (ViperSimNode *)user;
        float obs[VIPER_OBS_DIM];
        viper_env_write_obs_agent(e, jet, obs);
        Ort::MemoryInfo mi = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        int64_t os[2] = {1, VIPER_OBS_DIM}, hs[2] = {1, 128};
        Ort::Value in[2] = {Ort::Value::CreateTensor<float>(mi, obs, VIPER_OBS_DIM, os, 2),
                            Ort::Value::CreateTensor<float>(mi, self->hidden[jet].data(), 128, hs, 2)};
        const char *in_names[] = {"obs", "h_in"};
        const char *out_names[] = {"logits_0", "logits_1", "logits_2", "logits_3", "logits_4", "logits_5", "logits_6", "h_out"};
        auto out = self->session->Run(Ort::RunOptions{nullptr}, in_names, in, 2, out_names, 8);
        int32_t act[7];
        for (int b = 0; b < 7; b++) {
            const float *l = out[b].GetTensorData<float>();
            int n = VIPER_BRANCH_BINS[b], best = 0;
            for (int k = 1; k < n; k++) if (l[k] > l[best]) best = k;
            act[b] = best;
        }
        std::memcpy(self->hidden[jet].data(), out[7].GetTensorData<float>(), 128 * sizeof(float));
        viper_action_to_cmd(&e->jets[jet], act, cmd, w, cm);
    }
#endif
};

void initialize_viper_module(ModuleInitializationLevel p_level) {
    if (p_level != MODULE_INITIALIZATION_LEVEL_SCENE) return;
    ClassDB::register_class<ViperSimNode>();
}
void uninitialize_viper_module(ModuleInitializationLevel) {}

extern "C" GDExtensionBool GDE_EXPORT viper_library_init(GDExtensionInterfaceGetProcAddress p_get_proc_address,
        const GDExtensionClassLibraryPtr p_library, GDExtensionInitialization *r_initialization) {
    GDExtensionBinding::InitObject init_obj(p_get_proc_address, p_library, r_initialization);
    init_obj.register_initializer(initialize_viper_module);
    init_obj.register_terminator(uninitialize_viper_module);
    init_obj.set_minimum_library_initialization_level(MODULE_INITIALIZATION_LEVEL_SCENE);
    return init_obj.init();
}
