extern "C" {
void begin_prof_range_(long long *ordinal);
void end_prof_range_(long long *ordinal);
void begin_prof_range(const char *name);
void end_prof_range(const char *name);
}
