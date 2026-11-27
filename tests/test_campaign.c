/* test_campaign.c - the 2D war engine on its own: determinism, aircraft accounting, cause and effect (a destroyed bridge
 * starves the battalion beyond it; destroyed SAMs cut strike losses), and whole wars at high time compression.  Exit 0 = pass. */
#include <stdio.h>
#include <string.h>
#include "viper_campaign.h"

static int fails;
static void check(int ok, const char* what) { printf("  %s %s\n", ok ? "ok  " : "FAIL", what); fails += !ok; }
static int find(const ViperCampaign* c, const char* name) { for (int i = 0; i < c->n_obj; i++) if (!strcmp(c->obj[i].name, name)) return i; return -1; }
static ViperCampaign A, B;

int main(void) {
    char line[200];
    printf("[campaign]\n");
    /* determinism and accounting */
    viper_campaign_init(&A, 7); viper_campaign_init(&B, 7);
    int audit = 0;
    for (int h = 0; h < 72; h++) { viper_campaign_step(&A, 60); viper_campaign_step(&B, 60); audit += viper_campaign_audit(&A); }
    check(memcmp(&A, &B, sizeof A) == 0, "same seed, same war (3 days, byte-identical state)");
    snprintf(line, sizeof line, "aircraft accounting: owned = ready + turning + airborne every hour for 3 days (%d mismatches)", audit);
    check(audit == 0, line);
    /* a blown bridge starves the battalion beyond it */
    float sup[2]; int hops[2];
    for (int k = 0; k < 2; k++) {
        ViperCampaign* c = k ? &B : &A;
        viper_campaign_init(c, 11);
        int fw = find(c, "R-Front W"), br = find(c, "Bridge W");
        c->obj[fw].owner = VC_BLUE;
        for (int b = 0; b < c->n_bn; b++) if (c->bn[b].side == VC_RED && c->bn[b].node == fw) c->bn[b].node = (uint8_t)find(c, "R-Xroads W");
        c->bn[0].node = c->bn[0].dest = c->bn[0].next = (uint8_t)fw; c->bn[0].supply = 60.0f;
        if (k) c->obj[br].status = 0.0f;
        for (int b = 0; b < c->n_bn; b++) c->bn[b].dug_in = 1;
        viper_campaign_step(c, 61);
        hops[k] = c->obj[fw].hops;
        c->bn[0].dest = c->bn[0].node;
        viper_campaign_step(c, 300);
        sup[k] = c->bn[0].alive ? c->bn[0].supply : -1.0f;
    }
    snprintf(line, sizeof line, "bridgehead beyond Bridge W: supply route %d hops intact / %d cut; battalion supply after 6 h %.0f vs %.0f", hops[0], hops[1], sup[0], sup[1]);
    check(hops[0] > 0 && hops[1] < 0 && sup[0] > sup[1] + 15.0f, line);
    /* knocking out the SAMs opens the air: fewer Blue aircraft lost over 2 days, averaged over seeds */
    int lost[2] = { 0, 0 }, sorties[2] = { 0, 0 };
    for (int seed = 1; seed <= 6; seed++) for (int k = 0; k < 2; k++) {
        ViperCampaign* c = k ? &B : &A;
        viper_campaign_init(c, 100 + seed);
        if (k) for (int i = 0; i < c->n_obj; i++) if (c->obj[i].type == VO_SAM && c->obj[i].owner == VC_RED) c->obj[i].status = 0.0f, c->obj[i].value = 0.0f;
        viper_campaign_step(c, 2 * 1440);
        lost[k] += c->lost_to_sam[VC_BLUE]; sorties[k] += c->sorties[VC_BLUE];
    }
    snprintf(line, sizeof line, "Red SAMs alive / destroyed: Blue lost %d / %d aircraft to ground fire in %d / %d sorties", lost[0], lost[1], sorties[0], sorties[1]);
    check((float)lost[1] / sorties[1] < 0.8f * (float)lost[0] / sorties[0], line);
    /* bombing the factories cuts production */
    viper_campaign_init(&A, 21); viper_campaign_step(&A, 120);
    float before = A.production[VC_RED];
    for (int i = 0; i < A.n_obj; i++) if (A.obj[i].owner == VC_RED && (A.obj[i].type == VO_FACTORY || A.obj[i].type == VO_POWER)) A.obj[i].status = 10.0f;
    viper_campaign_step(&A, 60);
    snprintf(line, sizeof line, "Red supply production %.0f -> %.0f points/h after its factories and power plant are hit", before, A.production[VC_RED]);
    check(A.production[VC_RED] < 0.4f * before, line);
    /* whole wars */
    int ended = 0, captures = 0, days_total = 0;
    for (int seed = 1; seed <= 8; seed++) {
        viper_campaign_init(&A, seed);
        int day = 0;
        for (day = 0; day < 14 && A.winner < 0; day++) viper_campaign_step(&A, 1440);
        int cap = 0;
        for (int i = 0; i < A.n_log; i++) cap += strstr(A.log[i].text, "captured") != NULL;
        int bn[2] = { 0, 0 };
        for (int b = 0; b < A.n_bn; b++) bn[A.bn[b].side] += A.bn[b].alive;
        printf("    seed %d: %s after %d day(s); sorties %d/%d, aircraft lost %d/%d, air kills %d/%d, battalions left %d/%d, audit %d\n", seed,
               A.winner < 0 ? "no decision" : (A.winner ? "RED wins" : "BLUE wins"), day, A.sorties[0], A.sorties[1], A.aircraft_lost[0], A.aircraft_lost[1],
               A.kills_air[0], A.kills_air[1], bn[0], bn[1], viper_campaign_audit(&A));
        days_total += day; ended += A.winner >= 0; captures += cap; fails += viper_campaign_audit(&A) != 0;
    }
    snprintf(line, sizeof line, "8 wars of up to 14 days: %d decided, mean length %.1f days, captures logged %d", ended, days_total / 8.0, captures);
    check(ended >= 2 && captures > 0 && days_total >= 8 * 3, line);
    printf("CAMPAIGN: %s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
