/* hashner C ABI; README.md "C ABI" describes ownership, errors and thread safety. */
#ifndef HASHNER_H
#define HASHNER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct HashnerModel HashnerModel;

/* start and end are char offsets like spaCy's start_char and end_char; label indexes hashner_label. */
typedef struct HashnerEntity {
    size_t start;
    size_t end;
    uint32_t label;
} HashnerEntity;

/* Returns NULL on failure and sets *err when err is not NULL. */
HashnerModel *hashner_model_load(const char *dir, char **err);
void hashner_model_free(HashnerModel *model);
uint32_t hashner_label_count(const HashnerModel *model);
/* The string lives as long as the model; NULL when i is out of range. */
const char *hashner_label(const HashnerModel *model, uint32_t i);
/* text is len bytes of UTF-8; returns 0, or -1 with *err set; free *out with hashner_entities_free(*out, *n). */
int32_t hashner_entities(const HashnerModel *model, const uint8_t *text, size_t len, HashnerEntity **out,
                         size_t *n, char **err);
void hashner_entities_free(HashnerEntity *entities, size_t n);
void hashner_string_free(char *s);

#ifdef __cplusplus
}
#endif

#endif
